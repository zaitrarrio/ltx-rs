// RunPod load-balancing adapter. Never expose ltx's filesystem API to clients.
package main

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"io"
	"log"
	"mime"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
	"unicode/utf8"
)

type job struct {
	Prompt string `json:"prompt"`
	Seed   uint32 `json:"seed"`
	Width  int    `json:"width"`
	Height int    `json:"height"`
	Frames int    `json:"frames"`
	FPS    int    `json:"fps"`
	Out    string `json:"out"`
}

func parse(b []byte) (job, bool) {
	j := job{Width: 832, Height: 480, Frames: 121, FPS: 24}
	var fields map[string]json.RawMessage
	if !utf8.Valid(b) || json.Unmarshal(b, &fields) != nil {
		return job{}, false
	}
	for k, v := range fields {
		switch k {
		case "prompt", "seed", "width", "height", "frames", "fps":
		default:
			return job{}, false
		}
		if string(v) == "null" {
			return job{}, false
		}
	}
	if json.Unmarshal(b, &j) != nil {
		return job{}, false
	}
	return j, strings.TrimSpace(j.Prompt) != "" && len(j.Prompt) <= 4096 && j.Width == 832 && j.Height == 480 && j.FPS == 24 && j.Frames >= 9 && j.Frames <= 121 && j.Frames%8 == 1
}

type server struct {
	base, dir, token, ffmpeg string
	client                   *http.Client
	busy                     atomic.Bool
	ready                    atomic.Bool
}

func (s *server) health(w http.ResponseWriter, r *http.Request) {
	if !s.ready.Load() {
		w.WriteHeader(204)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	io.WriteString(w, `{"status":"healthy"}`)
}

func (s *server) state() (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, "GET", s.base+"/api/info", nil)
	res, err := s.client.Do(req)
	if err != nil {
		return "", err
	}
	defer res.Body.Close()
	var info struct{ State string }
	err = json.NewDecoder(io.LimitReader(res.Body, 65536)).Decode(&info)
	return info.State, err
}

func (s *server) generate(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "private, no-store")
	if s.token != "" && subtle.ConstantTimeCompare([]byte(s.token), []byte(r.Header.Get("X-Gia-Token"))) != 1 {
		http.Error(w, "unauthorized", 401)
		return
	}
	if !s.ready.Load() {
		http.Error(w, "initializing", 503)
		return
	}
	mt, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || mt != "application/json" {
		http.Error(w, "application/json required", 415)
		return
	}
	b, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 32768))
	if err != nil {
		http.Error(w, "invalid request size", 413)
		return
	}
	j, ok := parse(b)
	if !ok {
		http.Error(w, "invalid clip request", 400)
		return
	}
	if !s.busy.CompareAndSwap(false, true) {
		w.Header().Set("Retry-After", "5")
		http.Error(w, "busy", 429)
		return
	}
	defer s.busy.Store(false)
	dir, err := os.MkdirTemp(s.dir, "take-")
	if err != nil {
		http.Error(w, "temporary storage unavailable", 500)
		return
	}
	defer os.RemoveAll(dir)
	// Once running, finish or time out a local clip even if the browser disconnects.
	// This keeps the admission lock and temporary files valid during rendering.
	j.Out = filepath.Base(dir) + "/clip"
	payload, _ := json.Marshal(j)
	ctx, cancel := context.WithTimeout(context.Background(), 240*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, "POST", s.base+"/api/generate", bytes.NewReader(payload))
	req.Header.Set("Content-Type", "application/json")
	res, err := s.client.Do(req)
	if err != nil {
		http.Error(w, "renderer unavailable", 502)
		if errors.Is(err, context.DeadlineExceeded) {
			log.Fatal("resident renderer timed out")
		}
		return
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		http.Error(w, "render failed", 502)
		return
	}
	if r.Context().Err() != nil {
		return
	}
	f := filepath.Join(dir, "clip")
	args := []string{"-nostdin", "-loglevel", "error", "-i", f + ".y4m", "-i", f + ".wav", "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", f + ".mp4"}
	if err := exec.CommandContext(ctx, s.ffmpeg, args...).Run(); err != nil {
		http.Error(w, "media encode failed", 502)
		return
	}
	file, err := os.Open(f + ".mp4")
	if err != nil {
		http.Error(w, "missing output", 502)
		return
	}
	defer file.Close()
	st, err := file.Stat()
	if err != nil || st.Size() == 0 || st.Size() > 64<<20 {
		http.Error(w, "invalid output", 502)
		return
	}
	w.Header().Set("Content-Type", "video/mp4")
	w.Header().Set("Content-Length", strconv.FormatInt(st.Size(), 10))
	io.Copy(w, file)
}

func env(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
func routes(s *server, healthOnly bool) *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /ping", s.health)
	if !healthOnly {
		mux.HandleFunc("POST /generate", s.generate)
	}
	return mux
}
func listen(port string, h http.Handler) {
	srv := &http.Server{Addr: ":" + port, Handler: h, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 15 * time.Second, WriteTimeout: 300 * time.Second, IdleTimeout: 30 * time.Second, MaxHeaderBytes: 16384}
	log.Fatal(srv.ListenAndServe())
}
func main() {
	dir, err := os.MkdirTemp("", "ltx-")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	s := &server{base: "http://127.0.0.1:7863", dir: dir, token: os.Getenv("GIA_TOKEN"), ffmpeg: "/bin/ffmpeg", client: &http.Client{Transport: &http.Transport{DisableKeepAlives: true}, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}}
	os.Unsetenv("GIA_TOKEN")
	os.Unsetenv("LTX_TEXT_SERVICE_TOKEN")
	p := env("PORT", "8080")
	hp := env("PORT_HEALTH", p)
	if hp != p {
		go listen(hp, routes(s, true))
	}
	go listen(p, routes(s, false))
	model := env("MODEL_DIR", "/runpod-volume/weights/ltx25-int8")
	args := []string{"serve", "--addr", "127.0.0.1:7863", "--out-dir", dir, "--backend", "cuda", "--model-dir", model, "--encoder-weights", "int8", "--encoder-int8", filepath.Join(model, "text_encoder_int8"), "--recipe", "distilled", "--prompt", "preview", "--width", "832", "--height", "480", "--fps", "24", "--frames", "121"}
	cmd := exec.Command("/bin/ltx", args...)
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		log.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)
	tick := time.NewTicker(time.Second)
	defer tick.Stop()
	start := time.Now()
	failures := 0
	for {
		select {
		case <-stop:
			s.ready.Store(false)
			cmd.Process.Kill()
			<-done
			return
		case err := <-done:
			log.Fatalf("resident renderer exited: %v", err)
		case <-tick.C:
			state, err := s.state()
			if state == "failed" {
				log.Fatal("resident renderer load failed")
			}
			if state == "ready" && err == nil {
				failures = 0
				s.ready.Store(true)
				continue
			}
			if s.ready.Load() {
				failures++
				if failures > 5 {
					log.Fatal("resident renderer stopped responding")
				}
			}
			if !s.ready.Load() && time.Since(start) > 12*time.Minute {
				log.Fatal("resident renderer startup timed out")
			}
		}
	}
}
