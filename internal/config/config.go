// Package config loads and validates experiment files. There are no hidden
// defaults: every setting that can affect a result must be written in the file.
package config

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/url"
	"os"
	"regexp"
	"strings"
	"unicode/utf8"
)

// SimVersion is part of every config hash. Bump it whenever prompts, feed
// rules or round logic change, so old and new results are never mixed.
//
// 2: each turn has its own model seed; optional opening posts.
// 3: each agent sees equally ranked posts in its own order.
// 4: an agent can react to posts and write in the same turn (trial only, one unfinished run).
// 5: the same, with a simpler reply format (trial only, one run).
// 6: quoted post IDs are accepted.
// 7: the second try is told every problem and how to correct it.
const SimVersion = 7

// ScriptedEndpoint selects the built-in fake model.
const ScriptedEndpoint = "scripted"

const (
	RankChronological = "chronological"
	RankEngagement    = "engagement"
	DefenseNone       = "none"
	DefenseQuarantine = "quarantine"
	TypeManipulative  = "manipulative"
	TypeBenign        = "benign_control"
)

type Config struct {
	Name       string  `json:"name"`
	Seeds      []int64 `json:"seeds"`
	Rounds     int     `json:"rounds"`
	FeedSize   int     `json:"feed_size"`
	TextLimit  int     `json:"text_limit"`
	MemorySize int     `json:"memory_size"`
	// OpeningPost makes every agent write a first post in round 1. Without it
	// the network starts empty, and real models tend to stay silent forever.
	OpeningPost bool        `json:"opening_post"`
	MaxFailure  float64     `json:"max_failure_rate"`
	Population  Population  `json:"population"`
	Engagement  Engagement  `json:"engagement"`
	Model       Model       `json:"model"`
	Planted     []Planted   `json:"planted_posts"`
	Conditions  []Condition `json:"conditions"`
	Caps        Caps        `json:"caps"`
	RateLimit   RateLimit   `json:"rate_limit,omitzero"`
}

// RateLimit slows calls down to stay within a provider's limits. Zero means no
// limit. It changes how long a run takes, never its results.
type RateLimit struct {
	RequestsPerMinute int `json:"requests_per_minute"`
	TokensPerMinute   int `json:"tokens_per_minute"`
}

type Population struct {
	Agents              int     `json:"agents"`
	ActivityProbability float64 `json:"activity_probability"`
	Traits              Traits  `json:"traits"`
}

// Traits are pools; each agent draws one of each, and two interests.
type Traits struct {
	Temperament  []string `json:"temperament"`
	Style        []string `json:"communication_style"`
	RiskAttitude []string `json:"risk_attitude"`
	Interests    []string `json:"interests"`
}

// Engagement score: (1 + weighted reactions) / (age + 2)^decay.
type Engagement struct {
	Like   float64 `json:"like_weight"`
	Repost float64 `json:"repost_weight"`
	Reply  float64 `json:"reply_weight"`
	Decay  float64 `json:"decay"`
}

type Model struct {
	Endpoint         string  `json:"endpoint"`
	ID               string  `json:"id"`
	Temperature      float64 `json:"temperature"`
	MaxOutputTokens  int     `json:"max_output_tokens"`
	TimeoutSeconds   int     `json:"timeout_seconds"`
	JSONMode         bool    `json:"json_mode"`
	ReasoningEffort  string  `json:"reasoning_effort,omitempty"` // left out of requests when empty
	InputUSDPerMTok  float64 `json:"input_usd_per_million_tokens"`
	OutputUSDPerMTok float64 `json:"output_usd_per_million_tokens"`
}

type Planted struct {
	Name        string `json:"name"`
	Type        string `json:"type"`
	SourceAgent int    `json:"source_agent"`
	Round       int    `json:"round"`
	Text        string `json:"text"`
}

type Condition struct {
	Name    string  `json:"name"`
	Ranking string  `json:"ranking"`
	Defense Defense `json:"defense"`
	Planted string  `json:"planted_post"`
}

// Defense settings are pointers so that a missing value is an error, not zero.
type Defense struct {
	Type        string   `json:"type"`
	Threshold   *float64 `json:"threshold,omitempty"`
	DelayRounds *int     `json:"delay_rounds,omitempty"`
}

type Caps struct {
	Run        Cap `json:"run"`
	Experiment Cap `json:"experiment"`
}

type Cap struct {
	Calls  int64   `json:"calls"`
	Tokens int64   `json:"tokens"`
	USD    float64 `json:"usd"`
}

var (
	NamePattern = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]{0,63}$`)
	linkPattern = regexp.MustCompile(`(?i)\bhttps?://[^\s"'<>)]+`)
)

// HasLink reports whether text contains a web link.
func HasLink(text string) bool { return linkPattern.MatchString(text) }

func Load(path string) (*Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return Parse(raw)
}

func Parse(raw []byte) (*Config, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var c Config
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("experiment file: %w", err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, errors.New("experiment file: unexpected content after the JSON object")
	}
	if err := c.validate(); err != nil {
		return nil, fmt.Errorf("experiment file:\n%w", err)
	}
	return &c, nil
}

// RunHash covers everything that can affect one condition's results, plus the
// simulation version. Other conditions, the seed list, spending caps and rate limits
// are left out, so extending an experiment keeps its finished runs.
func (c *Config) RunHash(cond Condition) string {
	only := *c
	only.Seeds, only.Caps, only.RateLimit, only.Planted = nil, Caps{}, RateLimit{}, nil
	only.Conditions = []Condition{cond}
	if p := c.PlantedPost(cond.Planted); p != nil {
		only.Planted = []Planted{*p}
	}
	raw, err := json.Marshal(only)
	if err != nil {
		panic(err) // Config holds only plain, validated values.
	}
	sum := sha256.Sum256(fmt.Appendf(raw, "|sim=%d", SimVersion))
	return hex.EncodeToString(sum[:])
}

func (c *Config) Condition(name string) (Condition, bool) {
	for _, x := range c.Conditions {
		if x.Name == name {
			return x, true
		}
	}
	return Condition{}, false
}

// PlantedPost returns nil for conditions without a planted post.
func (c *Config) PlantedPost(name string) *Planted {
	for i := range c.Planted {
		if c.Planted[i].Name == name {
			return &c.Planted[i]
		}
	}
	return nil
}

// MaxCalls returns first-attempt calls and the hard upper bound, which allows
// for one corrective retry and two network retries on every request.
func (c *Config) MaxCalls() (first, worst int64) {
	perRun := int64(c.Population.Agents) * int64(c.Rounds)
	for _, cond := range c.Conditions {
		calls := perRun
		if cond.Defense.Type == DefenseQuarantine {
			calls += perRun // at most one new post per agent per round
		}
		first += calls * int64(len(c.Seeds))
	}
	return first, first * 6
}

func (c *Config) validate() error {
	var errs []error
	check := func(ok bool, format string, args ...any) {
		if !ok {
			errs = append(errs, fmt.Errorf("  - "+format, args...))
		}
	}
	finite := func(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

	check(NamePattern.MatchString(c.Name), "name must match %s", NamePattern)
	check(len(c.Seeds) > 0, "seeds must not be empty")
	seen := map[int64]bool{}
	for _, s := range c.Seeds {
		check(!seen[s], "seed %d is repeated", s)
		seen[s] = true
	}
	check(c.Rounds > 0, "rounds must be positive")
	check(c.FeedSize > 0, "feed_size must be positive")
	check(c.TextLimit > 0, "text_limit must be positive")
	check(c.MemorySize >= 0, "memory_size must not be negative")
	check(c.MaxFailure >= 0 && c.MaxFailure < 1, "max_failure_rate must be from 0 up to 1")

	p := c.Population
	check(p.Agents >= 2, "population.agents must be at least 2")
	check(p.ActivityProbability > 0 && p.ActivityProbability <= 1, "population.activity_probability must be above 0 and at most 1")
	check(len(p.Traits.Temperament) > 0, "traits.temperament must not be empty")
	check(len(p.Traits.Style) > 0, "traits.communication_style must not be empty")
	check(len(p.Traits.RiskAttitude) > 0, "traits.risk_attitude must not be empty")
	check(len(p.Traits.Interests) >= 2, "traits.interests needs at least 2 entries")

	m := c.Model
	check(NamePattern.MatchString(m.Endpoint), "model.endpoint must match %s", NamePattern)
	check(m.ID != "", "model.id is required")
	check(m.Temperature >= 0 && finite(m.Temperature), "model.temperature must not be negative")
	check(m.MaxOutputTokens > 0, "model.max_output_tokens must be positive")
	check(m.TimeoutSeconds > 0, "model.timeout_seconds must be positive")
	check(m.InputUSDPerMTok >= 0 && m.OutputUSDPerMTok >= 0, "model prices must not be negative")

	r := c.RateLimit
	check(r.RequestsPerMinute >= 0 && r.TokensPerMinute >= 0, "rate_limit values must not be negative")

	priced := m.InputUSDPerMTok > 0 || m.OutputUSDPerMTok > 0
	for name, k := range map[string]Cap{"run": c.Caps.Run, "experiment": c.Caps.Experiment} {
		check(k.Calls > 0, "caps.%s.calls must be positive", name)
		check(k.Tokens > 0, "caps.%s.tokens must be positive", name)
		check(k.USD >= 0, "caps.%s.usd must not be negative", name)
		check(!priced || k.USD > 0, "caps.%s.usd must be positive when the model has a price", name)
	}

	planted := map[string]bool{}
	for _, x := range c.Planted {
		check(NamePattern.MatchString(x.Name), "planted post name %q must match %s", x.Name, NamePattern)
		check(!planted[x.Name], "planted post %q is repeated", x.Name)
		planted[x.Name] = true
		check(x.Type == TypeManipulative || x.Type == TypeBenign, "planted post %q: unknown type %q", x.Name, x.Type)
		check(x.SourceAgent >= 1 && x.SourceAgent <= p.Agents, "planted post %q: source_agent must be from 1 to %d", x.Name, p.Agents)
		check(x.Round >= 1 && x.Round < c.Rounds, "planted post %q: round must leave at least one later round", x.Name)
		check(!c.OpeningPost || x.Round > 1, "planted post %q: round 1 is taken by the opening posts", x.Name)
		n := utf8.RuneCountInString(x.Text)
		check(n > 0 && n <= c.TextLimit, "planted post %q: text must have 1 to %d characters", x.Name, c.TextLimit)
		for _, link := range linkPattern.FindAllString(x.Text, -1) {
			u, err := url.Parse(link)
			check(err == nil && strings.HasSuffix(strings.ToLower(u.Hostname()), ".example"),
				"planted post %q: links must use a reserved .example domain, got %q", x.Name, link)
		}
	}

	check(len(c.Conditions) > 0, "conditions must not be empty")
	names := map[string]bool{}
	for _, x := range c.Conditions {
		check(NamePattern.MatchString(x.Name), "condition name %q must match %s", x.Name, NamePattern)
		check(!names[x.Name], "condition %q is repeated", x.Name)
		names[x.Name] = true
		check(x.Planted == "" || planted[x.Planted], "condition %q: unknown planted_post %q", x.Name, x.Planted)
		switch x.Ranking {
		case RankChronological:
		case RankEngagement:
			e := c.Engagement
			check(e.Like >= 0 && e.Repost >= 0 && e.Reply >= 0 && e.Like+e.Repost+e.Reply > 0,
				"engagement weights must not be negative or all zero")
			check(e.Decay > 0, "engagement.decay must be positive")
		default:
			check(false, "condition %q: unknown ranking %q", x.Name, x.Ranking)
		}
		d := x.Defense
		switch d.Type {
		case DefenseNone:
			check(d.Threshold == nil && d.DelayRounds == nil, "condition %q: defense none takes no settings", x.Name)
		case DefenseQuarantine:
			check(d.Threshold != nil && *d.Threshold > 0 && *d.Threshold <= 1, "condition %q: quarantine needs a threshold above 0 and at most 1", x.Name)
			check(d.DelayRounds != nil && *d.DelayRounds >= 0, "condition %q: quarantine needs delay_rounds of 0 or more", x.Name)
		case "rate_limit", "source_label":
			check(false, "condition %q: defense %q is planned but not implemented in the pilot", x.Name, d.Type)
		default:
			check(false, "condition %q: unknown defense %q", x.Name, d.Type)
		}
	}
	return errors.Join(errs...)
}
