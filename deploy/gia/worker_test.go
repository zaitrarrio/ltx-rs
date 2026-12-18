package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestFields(t *testing.T) {
	for _, bad := range []string{`{}`, `{"prompt":" "}`, `{"prompt":"x","seed":null}`, `{"prompt":"x","seed":-1}`, `{"prompt":"x","Seed":1}`, `{"prompt":"x","seed":4294967296}`, `{"prompt":"x","out":"foo"}`, `{"prompt":"x","cond":{"path":"/etc/passwd"}}`, `{"prompt":"x","fps":25}`, `{"prompt":"x","width":1920}`, `{"prompt":"x","height":999}`, `{"prompt":"x","frames":8}`, `{"prompt":"x","frames":129}`, `{"prompt":"x","text_service":"https://other"}`, `{"prompt":"` + strings.Repeat("é", 2049) + `"}`} {
		if _, ok := parse([]byte(bad)); ok {
			t.Fatal("accepted invalid clip")
		}
	}
	j, ok := parse([]byte(`{"prompt":"snow","seed":4294967295}`))
	if !ok || j.Width != 832 || j.Height != 480 || j.Frames != 121 || j.FPS != 24 {
		t.Fatal(j)
	}
}

func send(s *server, token, body string) *httptest.ResponseRecorder {
	w := httptest.NewRecorder()
	r := httptest.NewRequest("POST", "/generate", strings.NewReader(body))
	r.Header.Set("Content-Type", "application/json")
	r.Header.Set("X-Gia-Token", token)
	routes(s, false).ServeHTTP(w, r)
	return w
}

func TestHealthAndLimits(t *testing.T) {
	s := &server{token: "fixture"}
	for _, code := range []int{204, 200} {
		w := httptest.NewRecorder()
		routes(s, true).ServeHTTP(w, httptest.NewRequest("GET", "/ping", nil))
		if w.Code != code {
			t.Fatal(w.Code)
		}
		s.ready.Store(true)
	}
	if send(s, "", `{"prompt":"thin ice"}`).Code != 401 || send(s, s.token, strings.Repeat("x", 32769)).Code != 413 || send(s, s.token, "{}").Code != 400 {
		t.Fatal("validation")
	}
	s.busy.Store(true)
	if send(s, s.token, `{"prompt":"thin ice"}`).Code != 429 {
		t.Fatal("concurrent access")
	}
	w := httptest.NewRecorder()
	routes(s, true).ServeHTTP(w, httptest.NewRequest("POST", "/generate", nil))
	if w.Code != 404 {
		t.Fatal("health listener exposed generation")
	}
}

func TestEncode(t *testing.T) {
	ffmpeg, err := exec.LookPath(env("FFMPEG", "ffmpeg"))
	if err != nil {
		t.Fatal(err)
	}
	s := &server{dir: t.TempDir(), ffmpeg: ffmpeg, token: "fixture"}
	fixture := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/info" {
			io.WriteString(w, `{"state":"ready"}`)
			return
		}
		var j job
		if r.URL.Path != "/api/generate" || r.Header.Get("Origin") != "" || r.Header.Get("X-Gia-Token") != "" || json.NewDecoder(r.Body).Decode(&j) != nil || j.Prompt != "a lighthouse" || j.Seed != 42 || j.Frames != 9 || !strings.HasPrefix(j.Out, "take-") {
			t.Error("unexpected upstream")
			w.WriteHeader(400)
			return
		}
		path := filepath.Join(s.dir, j.Out)
		v := bytes.NewBufferString("YUV4MPEG2 W832 H480 F24:1 Ip A1:1 C444 XCOLORRANGE=FULL\n")
		frame := bytes.Repeat([]byte{128}, 832*480*3)
		for i := 0; i < 9; i++ {
			v.WriteString("FRAME\n")
			v.Write(frame)
		}
		if err := os.WriteFile(path+".y4m", v.Bytes(), 0600); err != nil {
			t.Error(err)
		}
		a := bytes.NewBufferString("RIFF")
		le := func(n int) { binary.Write(a, binary.LittleEndian, uint32(n)) }
		n := 48000 * 4 * 9 / 24
		le(36 + n)
		a.WriteString("WAVEfmt ")
		le(16)
		le(2<<16 | 1)
		le(48000)
		le(192000)
		le(16<<16 | 4)
		a.WriteString("data")
		le(n)
		a.Write(make([]byte, n))
		if err := os.WriteFile(path+".wav", a.Bytes(), 0600); err != nil {
			t.Error(err)
		}
		io.WriteString(w, `{"frames":9}`)
	}))
	defer fixture.Close()
	s.base = fixture.URL
	s.client = fixture.Client()
	if state, err := s.state(); state != "ready" || err != nil {
		t.Fatal(state, err)
	}
	s.ready.Store(true)
	w := send(s, s.token, `{"prompt":"a lighthouse","seed":42,"frames":9}`)
	if w.Code != 200 || w.Header().Get("Content-Type") != "video/mp4" || !bytes.Contains(w.Body.Bytes(), []byte("avc1")) || !bytes.Contains(w.Body.Bytes(), []byte("mp4a")) {
		t.Fatalf("failed to encode A/V, status %d length %d", w.Code, w.Body.Len())
	}
	if files, err := os.ReadDir(s.dir); err != nil || len(files) != 0 || s.busy.Load() {
		t.Fatal("clip cleanup")
	}
	if dest := os.Getenv("TEST_MP4"); dest != "" {
		if err := os.WriteFile(dest, w.Body.Bytes(), 0600); err != nil {
			t.Fatal(err)
		}
	}
}
