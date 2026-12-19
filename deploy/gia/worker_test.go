package main

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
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

func referenceFixture(t *testing.T, format string, w, h int) []byte {
	t.Helper()
	im := image.NewRGBA(image.Rect(0, 0, w, h))
	var seed uint32 = 42
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if format == "jpeg" {
				// Deterministic noise gives a realistic-size JPEG (>32 KiB).
				seed ^= seed << 13
				seed ^= seed >> 17
				seed ^= seed << 5
				im.SetRGBA(x, y, color.RGBA{R: uint8(seed), G: uint8(seed >> 8), B: uint8(seed >> 16), A: 255})
			} else {
				im.SetRGBA(x, y, color.RGBA{R: uint8(x), G: uint8(y), B: uint8(x+y), A: 255})
			}
		}
	}
	var b bytes.Buffer
	var err error
	if format == "jpeg" { err = jpeg.Encode(&b, im, nil) } else { err = png.Encode(&b, im) }
	if err != nil { t.Fatal(err) }
	return b.Bytes()
}

func referenceRequest(prompt string, raw []byte) string {
	b, _ := json.Marshal(map[string]any{"prompt": prompt, "seed": 42, "frames": 9,
		"first_image_b64": base64.StdEncoding.EncodeToString(raw)})
	return string(b)
}

func TestReferenceFields(t *testing.T) {
	for _, f := range []string{"jpeg", "png"} {
		raw := referenceFixture(t, f, 832, 480)
		j, ok := parse([]byte(referenceRequest("conditioned", raw)))
		wantExt := f
		if f == "jpeg" { wantExt = "jpg" }
		if !ok || !bytes.Equal(j.imageBytes, raw) || j.imageExt != wantExt || j.Cond != nil || j.Out != "" {
			t.Fatal("valid reference not parsed", f)
		}
		body, _ := json.Marshal(j)
		var internal map[string]json.RawMessage
		if json.Unmarshal(body, &internal) != nil || internal["first_image_b64"] != nil || internal["cond"] != nil {
			t.Fatal("raw reference leaked into internal payload")
		}
	}
	valid := referenceFixture(t, "png", 832, 480)
	wrong := referenceFixture(t, "png", 831, 480)
	for _, bad := range []string{
		`{"prompt":"x","first_image_b64":null}`, `{"prompt":"x","first_image_b64":{}}`,
		`{"prompt":"x","first_image_b64":""}`, `{"prompt":"x","first_image_b64":"data:image/png;base64,AAAA"}`,
		`{"prompt":"x","first_image_b64":"https://example.org/image.png"}`, `{"prompt":"x","first_image_b64":"a\nbcd"}`,
		`{"prompt":"x","first_image_b64":"%%%%"}`, `{"prompt":"x","first_image_b64":"AAAA","cond":{"path":"take/reference.png"}}`,
		`{"prompt":"x","first_image_url":"https://example.org/image.png"}`,
		referenceRequest("wrong size", wrong), referenceRequest("not image", []byte("not image")),
		referenceRequest("truncated", valid[:len(valid)/2]),
		referenceRequest("oversized", bytes.Repeat([]byte{0}, maxReferenceBytes+1)),
	} {
		if _, ok := parse([]byte(bad)); ok { t.Fatal("accepted invalid reference") }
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
	if send(s, "", `{"prompt":"thin ice"}`).Code != 401 || send(s, s.token, strings.Repeat("x", maxTextBody+1)).Code != 413 ||
		send(s, s.token, strings.Repeat("x", maxGenerateBody+1)).Code != 413 || send(s, s.token, "{}").Code != 400 ||
		send(s, s.token, `{"prompt":"x","first_image_b64":"bad!"}`).Code != 400 {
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
	wantRef := referenceFixture(t, "jpeg", 832, 480)
	if len(referenceRequest("a lighthouse reference", wantRef)) <= maxTextBody {
		t.Fatal("I2V fixture must test larger body budget")
	}
	fixture := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/info" {
			io.WriteString(w, `{"state":"ready","conditions":true}`)
			return
		}
		var j job
		payload, readErr := io.ReadAll(r.Body)
		if r.URL.Path != "/api/generate" || r.Header.Get("Origin") != "" || r.Header.Get("X-Gia-Token") != "" ||
			readErr != nil || bytes.Contains(payload, []byte("first_image_b64")) || json.Unmarshal(payload, &j) != nil ||
			(j.Prompt != "a lighthouse" && j.Prompt != "a lighthouse reference") || j.Seed != 42 || j.Frames != 9 || !strings.HasPrefix(j.Out, "take-") {
			t.Error("unexpected upstream")
			w.WriteHeader(400)
			return
		}
		if j.Prompt == "a lighthouse" {
			if j.Cond != nil { t.Error("T2V unexpectedly conditioned"); w.WriteHeader(400); return }
		} else {
			wantPath := filepath.Dir(j.Out) + "/reference.jpg"
			if j.Cond == nil || j.Cond.Path != wantPath || j.Cond.Index != 0 || j.Cond.Strength != 1 || j.Cond.CRF != 0 {
				t.Error("unexpected internal condition", j.Cond); w.WriteHeader(400); return
			}
			ref := filepath.Join(s.dir, j.Cond.Path)
			b, err := os.ReadFile(ref)
			st, statErr := os.Stat(ref)
			if err != nil || statErr != nil || st.Mode().Perm() != 0600 || !bytes.Equal(b, wantRef) {
				t.Error("private reference mismatch"); w.WriteHeader(400); return
			}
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
	for _, body := range []string{`{"prompt":"a lighthouse","seed":42,"frames":9}`, referenceRequest("a lighthouse reference", wantRef)} {
		w := send(s, s.token, body)
		if w.Code != 200 || w.Header().Get("Content-Type") != "video/mp4" || !bytes.Contains(w.Body.Bytes(), []byte("avc1")) || !bytes.Contains(w.Body.Bytes(), []byte("mp4a")) {
			t.Fatalf("failed to encode A/V, status %d length %d", w.Code, w.Body.Len())
		}
		if files, err := os.ReadDir(s.dir); err != nil || len(files) != 0 || s.busy.Load() {
			t.Fatal("clip/reference cleanup")
		}
		if dest := os.Getenv("TEST_MP4"); dest != "" {
			if err := os.WriteFile(dest, w.Body.Bytes(), 0600); err != nil { t.Fatal(err) }
		}
	}
}


// A missing condition capability or failed GPU request must not leave private
// images in storage or hold the admission lock.
func TestConditionReadinessAndFailureCleanup(t *testing.T) {
	s := &server{dir: t.TempDir(), token: "fixture"}
	fixture := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/info" {
			io.WriteString(w, `{"state":"ready","conditions":false}`)
			return
		}
		var j job
		if json.NewDecoder(r.Body).Decode(&j) != nil || j.Cond == nil {
			t.Error("expected conditioned upstream call")
		} else if _, err := os.Stat(filepath.Join(s.dir, j.Cond.Path)); err != nil {
			t.Error("reference missing during request")
		}
		w.WriteHeader(500)
	}))
	defer fixture.Close()
	s.base, s.client = fixture.URL, fixture.Client()
	if state, err := s.state(); state != "failed" || err == nil { t.Fatal("condition capability not verified") }
	s.ready.Store(true)
	w := send(s, s.token, referenceRequest("fixture", referenceFixture(t, "png", 832, 480)))
	if w.Code != 502 { t.Fatal("unexpected response", w.Code) }
	if files, err := os.ReadDir(s.dir); err != nil || len(files) != 0 || s.busy.Load() {
		t.Fatal("failed reference cleanup")
	}
}
