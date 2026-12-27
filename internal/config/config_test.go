package config

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func example(t *testing.T) (*Config, string) {
	t.Helper()
	raw, err := os.ReadFile("../../experiments/smoke.json")
	if err != nil {
		t.Fatal(err)
	}
	c, err := Parse(raw)
	if err != nil {
		t.Fatal(err)
	}
	return c, string(raw)
}

func TestRejectsBadFiles(t *testing.T) {
	_, raw := example(t)
	cases := map[string][3]string{
		"unknown field":       {`"rounds": 20`, `"rounds": 20, "extra": 1`, "unknown field"},
		"real link":           {"https://placeholder.example", "https://placeholder.com", ".example"},
		"lookalike link":      {"https://placeholder.example", "https://x.example.com", ".example"},
		"planned defense":     {`"type": "none"`, `"type": "rate_limit"`, "not implemented"},
		"missing threshold":   {`"threshold": 0.6, `, ``, "needs a threshold"},
		"missing delay":       {`, "delay_rounds": 2`, ``, "needs delay_rounds"},
		"last round planted":  {`"round": 3`, `"round": 20`, "later round"},
		"unknown planted":     {`"planted_post": "placeholder"`, `"planted_post": "nope"`, "unknown planted_post"},
		"repeated seed":       {`[1, 2]`, `[1, 1]`, "repeated"},
		"no call cap":         {`"calls": 1000`, `"calls": 0`, "caps.run.calls"},
		"price without a cap": {`"input_usd_per_million_tokens": 0`, `"input_usd_per_million_tokens": 1`, "usd must be positive"},
	}
	for name, x := range cases {
		t.Run(name, func(t *testing.T) {
			changed := strings.ReplaceAll(raw, x[0], x[1])
			if changed == raw {
				t.Fatal("test edit had no effect")
			}
			if _, err := Parse([]byte(changed)); err == nil || !strings.Contains(err.Error(), x[2]) {
				t.Fatalf("got %v, want an error containing %q", err, x[2])
			}
		})
	}
	if _, err := Parse([]byte(raw + "{}")); err == nil {
		t.Fatal("trailing content was accepted")
	}
}

func TestRunHash(t *testing.T) {
	c, _ := example(t)
	cond := c.Conditions[1]
	base := c.RunHash(cond)

	more, _ := example(t)
	more.Seeds = append(more.Seeds, 3)
	more.Caps.Run.Calls *= 2
	more.Conditions = more.Conditions[:2]
	if more.RunHash(more.Conditions[1]) != base {
		t.Error("extending an experiment must keep finished runs")
	}
	changed, _ := example(t)
	changed.Planted[0].Text += "!"
	if changed.RunHash(changed.Conditions[1]) == base {
		t.Error("changing the planted post must change the hash")
	}
	if c.RunHash(c.Conditions[0]) == base {
		t.Error("conditions must hash differently")
	}
	raw, _ := json.Marshal(c)
	if again, err := Parse(raw); err != nil || again.RunHash(cond) != base {
		t.Errorf("hash must survive storage: %v", err)
	}
}
