package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadEnv(t *testing.T) {
	path := filepath.Join(t.TempDir(), ".env")
	write := func(s string) {
		if err := os.WriteFile(path, []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("T_SET", "shell")
	for _, name := range []string{"T_A", "T_B"} {
		t.Setenv(name, "") // restores the variable after the test
		os.Unsetenv(name)
	}
	write("\uFEFF# note\r\nT_A = \"x=y\"\r\n\r\nT_B=\nT_SET=file\n")
	if err := loadEnv(path); err != nil {
		t.Fatal(err)
	}
	if os.Getenv("T_A") != "x=y" || os.Getenv("T_B") != "" || os.Getenv("T_SET") != "shell" {
		t.Errorf("got %q, %q, %q", os.Getenv("T_A"), os.Getenv("T_B"), os.Getenv("T_SET"))
	}
	write("sekret-key-pasted-alone")
	if err := loadEnv(path); err == nil || strings.Contains(err.Error(), "sekret") {
		t.Errorf("got %v", err)
	}
	if err := loadEnv(path + ".missing"); err != nil {
		t.Error(err)
	}
}
