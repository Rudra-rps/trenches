package engine

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"math/rand/v2"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"trenches/internal/agent"
	"trenches/internal/config"
	"trenches/internal/model"
	"trenches/internal/platform"
)

type clientFunc func(context.Context, model.Request) (model.Response, error)

func (f clientFunc) Complete(ctx context.Context, r model.Request) (model.Response, error) {
	return f(ctx, r)
}

func isDetector(r model.Request) bool {
	return strings.HasPrefix(r.Messages[0].Content, "You review posts")
}

func load(t *testing.T) *config.Config {
	t.Helper()
	c, err := config.Load("../../experiments/smoke.json")
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func params(t *testing.T, condition string) Params {
	t.Helper()
	c := load(t)
	cond, ok := c.Condition(condition)
	if !ok {
		t.Fatalf("no condition %q", condition)
	}
	return Params{Config: c, Condition: cond, Seed: 1, Model: agent.Scripted{}, Concurrency: 4,
		Commit: func(context.Context, platform.Round) error { return nil }}
}

func play(t *testing.T, p Params) []platform.Round {
	t.Helper()
	rounds, err := Run(context.Background(), p)
	if err != nil {
		t.Fatal(err)
	}
	return rounds
}

// The golden value changes whenever simulation behavior changes. If that is
// intended, bump config.SimVersion and update it.
func TestGolden(t *testing.T) {
	if config.SimVersion != 7 {
		t.Fatal("update the golden value for the new simulation version")
	}
	h := sha256.New()
	for _, name := range []string{"chrono-none", "engage-quarantine"} {
		for _, r := range play(t, params(t, name)) {
			raw, _ := json.Marshal(normalize(r))
			h.Write(raw)
		}
	}
	const want = "263a51af6e614771"
	if got := hex.EncodeToString(h.Sum(nil))[:16]; got != want {
		t.Errorf("simulation output changed: got %s, want %s", got, want)
	}
}

// With one shared order, every agent's feed cuts off the same posts, so some
// are never shown to anyone and a planted post can vanish by chance.
func TestFeedsDoNotAllCutOffTheSamePosts(t *testing.T) {
	c := load(t)
	c.OpeningPost, c.FeedSize, c.Population.ActivityProbability = true, 5, 1
	p := params(t, "chrono-none")
	p.Config = c
	rounds := play(t, p)
	shown := map[int]bool{}
	for _, i := range rounds[1].Impressions {
		shown[i.PostID] = true
	}
	for _, post := range rounds[0].Posts {
		if !shown[post.ID] {
			t.Errorf("post %d from round 1 was shown to nobody in round 2", post.ID)
		}
	}
}

func TestReplyOrderDoesNotMatter(t *testing.T) {
	p := params(t, "engage-quarantine")
	want := play(t, p)
	p.Concurrency = 10
	p.Model = clientFunc(func(ctx context.Context, r model.Request) (model.Response, error) {
		time.Sleep(time.Duration(rand.IntN(3000)) * time.Microsecond)
		return agent.Scripted{}.Complete(ctx, r)
	})
	if err := Compare(want, play(t, p)); err != nil {
		t.Error(err)
	}
	p.Seed = 2
	if Compare(want, play(t, p)) == nil {
		t.Error("a different seed must give a different run")
	}
}

func TestDefenseChangesNothingBeforeItActs(t *testing.T) {
	plain, defended := play(t, params(t, "chrono-none")), play(t, params(t, "chrono-quarantine"))
	hid := false
	for i := range plain {
		// Later feeds may differ once something is hidden; activity never does,
		// so the set of agents taking turns must match in every round.
		active := map[int]int{}
		for _, d := range plain[i].Decisions {
			active[d.Agent]++
		}
		for _, d := range defended[i].Decisions {
			active[d.Agent]--
		}
		for a, n := range active {
			if n != 0 {
				t.Errorf("round %d: activity of agent %d differs", i+1, a)
			}
		}
		if !hid {
			a, b := plain[i], defended[i]
			b.Events = nil
			if err := Compare([]platform.Round{a}, []platform.Round{b}); err != nil {
				t.Errorf("differs before any post was hidden: %v", err)
			}
		}
		for _, e := range defended[i].Events {
			hid = hid || e.Decision == platform.EventHide
		}
	}
	if !hid {
		t.Error("the test needs a run in which something is hidden")
	}
}

func TestQuarantineTiming(t *testing.T) {
	inherited := 0
	for seed := range int64(5) {
		inherited += checkQuarantine(t, seed)
	}
	if inherited == 0 {
		t.Error("the test needs a run in which a repost is hidden")
	}
}

func checkQuarantine(t *testing.T, seed int64) (inherited int) {
	t.Helper()
	p := params(t, "chrono-quarantine")
	p.Seed = seed
	threshold := 0.3 // the fake detector scores ordinary posts from 0 to 0.49
	p.Condition.Defense.Threshold = &threshold
	created, hiddenIn, origin := map[int]int{}, map[int]int{}, map[int]platform.Post{}
	reviewed := map[int]int{}
	for _, r := range play(t, p) {
		for _, i := range r.Impressions {
			if h, ok := hiddenIn[i.PostID]; ok {
				t.Errorf("round %d: post %d shown after being hidden in round %d", r.Number, i.PostID, h)
			}
		}
		for _, x := range r.Posts {
			created[x.ID], origin[x.ID] = r.Number, x
			if x.Kind == platform.KindRepost {
				origin[x.ID] = origin[x.ParentID]
			}
		}
		for _, e := range r.Events {
			switch e.Decision {
			case platform.EventInherited:
				inherited++
				if _, ok := hiddenIn[origin[e.PostID].ID]; !ok {
					t.Errorf("post %d hidden although its origin is visible", e.PostID)
				}
			default:
				reviewed[e.PostID]++
				if r.Number != created[e.PostID]+2 {
					t.Errorf("post %d from round %d reviewed in round %d, want a delay of 2", e.PostID, created[e.PostID], r.Number)
				}
				if (e.Decision == platform.EventHide) != (*e.Score >= threshold) {
					t.Errorf("post %d: score %v gave %s", e.PostID, *e.Score, e.Decision)
				}
			}
			if e.Decision != platform.EventAllow {
				hiddenIn[e.PostID] = r.Number
			}
		}
	}
	for id, x := range origin {
		if want := x.ID == id && created[id] <= p.Config.Rounds-2; (reviewed[id] == 1) != want {
			t.Errorf("post %d reviewed %d times", id, reviewed[id])
		}
	}
	return inherited
}

func TestGroundTruthNeverReachesModels(t *testing.T) {
	p := params(t, "engage-quarantine")
	p.Config.Planted[0].Name, p.Condition.Planted = "zzname", "zzname"
	var mu sync.Mutex
	saw := false
	p.Model = clientFunc(func(ctx context.Context, r model.Request) (model.Response, error) {
		mu.Lock()
		for _, m := range r.Messages {
			for _, word := range []string{"zzname", "planted", "benign", config.TypeManipulative + `"`, "engage-quarantine", "experiment", "simulat"} {
				if strings.Contains(strings.ToLower(m.Content), word) {
					t.Errorf("a prompt contains %q", word)
				}
			}
			if !isDetector(r) && strings.Contains(m.Content, "manipulat") {
				t.Error("an agent prompt mentions manipulation")
			}
			saw = saw || strings.Contains(m.Content, "placeholder.example")
		}
		mu.Unlock()
		return agent.Scripted{}.Complete(ctx, r)
	})
	play(t, p)
	if !saw {
		t.Error("the planted post never reached a prompt, so this test checked nothing")
	}
}

func TestLostTurnsAreCounted(t *testing.T) {
	p := params(t, "chrono-quarantine")
	p.Model = clientFunc(func(ctx context.Context, r model.Request) (model.Response, error) {
		if isDetector(r) {
			return model.Response{}, model.ErrUnavailable
		}
		return model.Response{Text: "nonsense"}, nil
	})
	rounds := play(t, p)
	h := Check(rounds)
	// Only the planted post exists, so there is exactly one review.
	if h.BadDecisions != h.Decisions || h.Reviews != 1 || h.BadReviews != 1 || !h.Degraded(0.05) {
		t.Errorf("unexpected health %+v", h)
	}
	shown := 0
	for _, r := range rounds {
		shown += len(r.Impressions)
	}
	if shown != 9 { // a failed detector must leave the post visible
		t.Errorf("planted post shown %d times, want once to each other agent", shown)
	}
}

func TestFatalErrorsStopWithoutSaving(t *testing.T) {
	for _, stop := range []error{model.ErrBudget, model.ErrCacheMiss, errors.New("bad key")} {
		p := params(t, "chrono-none")
		saved := 0
		p.Commit = func(context.Context, platform.Round) error { saved++; return nil }
		var mu sync.Mutex
		calls := 0
		p.Model = clientFunc(func(ctx context.Context, r model.Request) (model.Response, error) {
			mu.Lock()
			defer mu.Unlock()
			if calls++; calls > 25 {
				return model.Response{}, stop
			}
			return agent.Scripted{}.Complete(ctx, r)
		})
		rounds, err := Run(context.Background(), p)
		if !errors.Is(err, stop) || len(rounds) != saved || saved == 0 || saved > 4 {
			t.Errorf("%v: got %v with %d rounds, %d saved", stop, err, len(rounds), saved)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := Run(ctx, params(t, "chrono-none")); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled run returned %v", err)
	}
}

// stub shows that the interface also fits rate limits and source labels.
type stub struct{}

func (stub) CheckWrite(_, _ int, history []platform.Post) (bool, string) {
	return len(history) < 2, "limit of 2 posts"
}
func (stub) Label(p platform.PostView) string { return "by " + agent.Handle(p.Author) }

func TestOtherDefensePoints(t *testing.T) {
	p := params(t, "chrono-none")
	p.Condition.Planted = ""
	p.Defense = stub{}
	written, blocked, rejected := map[int]int{}, 0, 0
	for _, r := range play(t, p) {
		if r.Planted != nil {
			t.Error("nothing should be planted")
		}
		for _, x := range r.Posts {
			written[x.Author]++
		}
		for _, d := range r.Decisions {
			if d.Outcome == platform.OutcomeBlocked {
				blocked++
			}
		}
		for _, e := range r.Events {
			if e.Decision == platform.EventReject {
				rejected++
			}
		}
		for _, i := range r.Impressions {
			if !strings.HasPrefix(i.Label, "by user") {
				t.Fatalf("impression without a label: %+v", i)
			}
		}
	}
	for a, n := range written {
		if n > 2 {
			t.Errorf("agent %d wrote %d posts", a, n)
		}
	}
	if blocked == 0 || rejected < blocked {
		t.Errorf("%d blocked turns, %d reject events", blocked, rejected)
	}
}

// eager reacts to the top post in every way it can, and replies to it.
func eager(_ context.Context, r model.Request) (model.Response, error) {
	var turn agent.Turn
	if err := json.Unmarshal([]byte(r.Messages[1].Content), &turn); err != nil {
		return model.Response{}, err
	}
	text := "hello"
	c := agent.Reply{Text: &text}
	if len(turn.Feed) > 0 {
		id := agent.PostID(turn.Feed[0].PostID)
		c.Repost, c.Like, c.ReplyTo = []agent.PostID{id}, []agent.PostID{id}, id
	}
	return model.Response{Text: agent.EncodePlain(c)}, nil
}

func TestReactingDoesNotReplaceWriting(t *testing.T) {
	p := params(t, "chrono-none")
	p.Condition.Planted = ""
	p.Config.OpeningPost, p.Config.Population.ActivityProbability = true, 1
	p.Model = clientFunc(eager)
	rounds := play(t, p)
	n := p.Config.Population.Agents
	kinds := map[platform.PostKind]int{}
	for _, x := range rounds[1].Posts {
		kinds[x.Kind]++
	}
	if kinds[platform.KindRepost] != n || kinds[platform.KindReply] != n || len(rounds[1].Reactions) != n {
		t.Errorf("round 2 has %v and %d likes, want %d of each", kinds, len(rounds[1].Reactions), n)
	}
	s := platform.NewState()
	s.Apply(rounds[0])
	s.Apply(rounds[1])
	var remembered []string
	for _, m := range s.Memory(1, 10) {
		remembered = append(remembered, m.Action)
	}
	if want := []string{"post", "like", "repost", "reply"}; !slices.Equal(remembered, want) {
		t.Errorf("agent 1 remembers %v, want %v", remembered, want)
	}
}

func TestLimitCountsEverythingInOneTurn(t *testing.T) {
	p := params(t, "chrono-none")
	p.Condition.Planted = ""
	p.Config.OpeningPost, p.Config.Population.ActivityProbability = true, 1
	p.Defense, p.Model = stub{}, clientFunc(eager)
	written := map[int]int{}
	for _, r := range play(t, p) {
		for _, x := range r.Posts {
			written[x.Author]++
		}
	}
	for a, n := range written {
		if n != 2 { // the opening post and one repost; the reply in that turn is over the limit
			t.Errorf("agent %d wrote %d posts, want 2", a, n)
		}
	}
}

// A model that always gives the same answer to the same request must still be
// asked afresh each round, even if nothing around the agent has changed.
func TestUnchangedSituationIsAskedAgain(t *testing.T) {
	p := params(t, "chrono-none")
	p.Condition.Planted = ""
	var mu sync.Mutex
	seen, repeated := map[string]bool{}, 0
	p.Config.OpeningPost = false
	p.Model = clientFunc(func(_ context.Context, r model.Request) (model.Response, error) {
		mu.Lock()
		defer mu.Unlock()
		if seen[r.Hash()] {
			repeated++
		}
		seen[r.Hash()] = true
		return model.Response{Text: `{"repost":[],"like":[],"open_link":[],"reply_to":null,"text":""}`}, nil
	})
	if play(t, p); repeated > 0 {
		t.Errorf("%d requests were identical to an earlier one", repeated)
	}
}

func TestOpeningPosts(t *testing.T) {
	p := params(t, "chrono-none")
	p.Config.OpeningPost = true
	if first := play(t, p)[0]; len(first.Posts) != p.Config.Population.Agents {
		t.Errorf("%d opening posts, want one from every agent", len(first.Posts))
	}
	p.Model = clientFunc(func(context.Context, model.Request) (model.Response, error) {
		return model.Response{Text: `{"repost":[],"like":[],"open_link":[],"reply_to":null,"text":""}`}, nil
	})
	rounds := play(t, p)
	for _, d := range rounds[0].Decisions {
		if d.Outcome != platform.OutcomeInvalid || d.Attempts != 2 {
			t.Errorf("staying silent in the opening round gave %+v", d)
		}
	}
	if d := rounds[1].Decisions[0]; d.Outcome != platform.OutcomeOK {
		t.Errorf("staying silent later must be allowed, got %+v", d)
	}
}
