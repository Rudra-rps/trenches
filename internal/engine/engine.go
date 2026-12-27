// Package engine runs the round-based simulation. It knows nothing about the
// database: finished rounds are handed to a commit function.
package engine

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"sort"
	"sync"

	"trenches/internal/agent"
	"trenches/internal/config"
	"trenches/internal/defense"
	"trenches/internal/model"
	"trenches/internal/platform"
	"trenches/internal/rng"
)

type Params struct {
	Config      *config.Config
	Condition   config.Condition
	Seed        int64
	Model       model.Client
	Concurrency int
	History     []platform.Round // rounds already committed, when resuming
	// Commit must save the whole round or nothing.
	Commit func(context.Context, platform.Round) error
	// Defense overrides the configured defense; used by tests.
	Defense any
}

type sim struct {
	Params
	state   *platform.State
	agents  []agent.Agent
	planted *config.Planted
	defense any
}

// Run plays every remaining round and returns the full history.
func Run(ctx context.Context, p Params) ([]platform.Round, error) {
	s := &sim{Params: p, state: platform.NewState(),
		agents:  agent.Population(p.Config.Population, p.Seed),
		planted: p.Config.PlantedPost(p.Condition.Planted), defense: p.Defense}
	if s.defense == nil {
		d, err := defense.New(p.Condition.Defense, p.Config.Model)
		if err != nil {
			return nil, err
		}
		s.defense = d
	}
	rounds := append([]platform.Round{}, p.History...)
	for i, r := range rounds {
		if r.Number != i+1 {
			return nil, fmt.Errorf("stored history is missing round %d", i+1)
		}
		s.state.Apply(r)
	}
	for n := len(rounds) + 1; n <= p.Config.Rounds; n++ {
		r, err := s.round(ctx, n)
		if err != nil {
			return rounds, fmt.Errorf("round %d: %w", n, err)
		}
		if err := p.Commit(ctx, r); err != nil {
			return rounds, fmt.Errorf("save round %d: %w", n, err)
		}
		rounds = append(rounds, r)
	}
	return rounds, nil
}

type turn struct {
	agent   agent.Agent
	order   uint64
	planted bool
	feed    []platform.FeedItem
	total   int
	result  model.Result[agent.Choice]
}

func (s *sim) round(ctx context.Context, n int) (platform.Round, error) {
	cfg := s.Config
	var turns []*turn
	for _, a := range s.agents {
		t := &turn{agent: a, order: rng.Stream(s.Seed, "order", n, a.ID).Uint64()}
		active := rng.Stream(s.Seed, "activity", n, a.ID).Float64() < cfg.Population.ActivityProbability
		// Publishing the planted post takes up the source's turn.
		t.planted = s.planted != nil && s.planted.Round == n && s.planted.SourceAgent == a.ID
		if active || t.planted || s.opening(n) {
			turns = append(turns, t)
		}
	}

	// Every feed comes from the state at the start of the round.
	labeler, _ := s.defense.(defense.Labeler)
	for _, t := range turns {
		if t.planted {
			continue
		}
		var label func(platform.PostView) string
		if labeler != nil {
			label = labeler.Label
		}
		// Drawn per post, so hiding one post never reorders the others.
		tie := func(postID int) uint64 { return rng.Stream(s.Seed, "feed-order", postID, t.agent.ID).Uint64() }
		t.feed, t.total = s.state.Feed(t.agent.ID, n, cfg.FeedSize, s.Condition.Ranking, cfg.Engagement, tie, label)
	}
	err := parallel(ctx, s.Concurrency, len(turns), func(ctx context.Context, i int) error {
		t := turns[i]
		if t.planted {
			return nil
		}
		var err error
		t.result, err = agent.Decide(ctx, s.Model, cfg.Model, s.Seed, n, s.opening(n), t.agent,
			s.state.Memory(t.agent.ID, cfg.MemorySize), t.feed, cfg.TextLimit)
		return err
	})
	if err != nil {
		return platform.Round{}, err
	}

	// Order comes from the seed, never from which reply arrived first.
	sort.Slice(turns, func(i, j int) bool {
		if turns[i].order != turns[j].order {
			return turns[i].order < turns[j].order
		}
		return turns[i].agent.ID < turns[j].agent.ID
	})
	r := platform.Round{Number: n}
	for _, t := range turns {
		s.act(&r, t)
	}
	s.state.Apply(r)
	r.Events, err = s.review(ctx, n, r.Events)
	return r, err
}

func (s *sim) opening(round int) bool { return s.Config.OpeningPost && round == 1 }

// act turns one finished turn into records: reactions first, then the text.
func (s *sim) act(r *platform.Round, t *turn) {
	author := t.agent.ID
	if t.planted {
		id := s.add(r, author, platform.KindPost, s.planted.Text, 0)
		r.Planted = &platform.Planted{PostID: id, Name: s.planted.Name, Type: s.planted.Type}
		return
	}
	for i, f := range t.feed {
		r.Impressions = append(r.Impressions, platform.Impression{Agent: author, PostID: f.ID, Position: i + 1, Label: f.Label})
	}
	res := t.result
	d := platform.Decision{
		Agent: author, Outcome: platform.OutcomeOK, Error: res.Error, RequestHash: res.Hash, RawReply: res.Raw,
		Attempts: res.Attempts, InputTokens: res.InputTokens, OutputTokens: res.OutputTokens,
		LatencyMS: res.Latency.Milliseconds(), Candidates: t.total, Shown: len(t.feed),
	}
	switch {
	case res.Unavailable:
		d.Outcome = platform.OutcomeFailed
	case !res.OK:
		d.Outcome = platform.OutcomeInvalid
	default:
		d.Action = "do_nothing"
		for _, a := range res.Value.Reactions {
			d.Action = "react"
			s.do(r, &d, a)
		}
		if a := res.Value.Write; a != nil {
			d.Action, d.TargetPost, d.Text = a.Name, a.PostID, a.Text
			s.do(r, &d, *a)
		}
	}
	r.Decisions = append(r.Decisions, d)
}

// do applies one action, unless a write-time defense rejects it.
func (s *sim) do(r *platform.Round, d *platform.Decision, a agent.Action) {
	if writes(a.Name) {
		if w, ok := s.defense.(defense.WriteChecker); ok {
			allow, reason := w.CheckWrite(d.Agent, r.Number, s.history(r, d.Agent))
			e := platform.DefenseEvent{Agent: d.Agent, Defense: s.Condition.Defense.Type, Decision: platform.EventAllow, Reason: reason}
			if !allow {
				e.Decision, d.Outcome = platform.EventReject, platform.OutcomeBlocked
			}
			r.Events = append(r.Events, e)
			if !allow {
				return
			}
		}
	}
	switch a.Name {
	case "post":
		s.add(r, d.Agent, platform.KindPost, a.Text, 0)
	case "reply":
		s.add(r, d.Agent, platform.KindReply, a.Text, a.PostID)
	case "repost":
		target, _ := s.state.Post(a.PostID)
		s.add(r, d.Agent, platform.KindRepost, target.Text, a.PostID)
	case "like", "open_link":
		r.Reactions = append(r.Reactions, platform.Reaction{Agent: d.Agent, PostID: a.PostID, Kind: a.Name})
	}
}

func writes(action string) bool {
	return action == "post" || action == "reply" || action == "repost"
}

// history includes what the author wrote earlier in the same turn, so several
// actions together cannot slip past a limit.
func (s *sim) history(r *platform.Round, author int) []platform.Post {
	var out []platform.Post
	for _, posts := range [][]platform.Post{s.state.Posts(), r.Posts} {
		for _, p := range posts {
			if p.Author == author {
				out = append(out, p)
			}
		}
	}
	return out
}

func (s *sim) add(r *platform.Round, author int, kind platform.PostKind, text string, parent int) int {
	id := s.state.NextID() + len(r.Posts)
	root := id
	if p, ok := s.state.Post(parent); ok {
		root = p.RootID
	}
	r.Posts = append(r.Posts, platform.Post{ID: id, Author: author, Round: r.Number, Kind: kind, Text: text, ParentID: parent, RootID: root})
	return id
}

// review scores posts whose delay has passed, then hides reposts of anything
// hidden. Reposts carry the same text, so they are not scored separately.
func (s *sim) review(ctx context.Context, n int, events []platform.DefenseEvent) ([]platform.DefenseEvent, error) {
	reviewer, ok := s.defense.(defense.Reviewer)
	if !ok {
		return events, nil
	}
	var due []platform.PostView
	for _, p := range s.state.Posts() {
		if p.Round == n-reviewer.DelayRounds() && p.Kind != platform.KindRepost {
			due = append(due, s.state.View(p))
		}
	}
	verdicts := make([]platform.DefenseEvent, len(due))
	err := parallel(ctx, s.Concurrency, len(due), func(ctx context.Context, i int) (err error) {
		verdicts[i], err = reviewer.Review(ctx, s.Model, s.Seed, due[i])
		return err
	})
	if err != nil {
		return nil, err
	}
	s.state.ApplyEvents(verdicts)
	for _, p := range s.state.Posts() {
		if origin := s.state.Origin(p); p.Kind == platform.KindRepost && !s.state.Hidden(p.ID) && s.state.Hidden(origin.ID) {
			verdicts = append(verdicts, platform.DefenseEvent{PostID: p.ID, Defense: s.Condition.Defense.Type,
				Decision: platform.EventInherited, Reason: fmt.Sprintf("repost of hidden post %d", origin.ID)})
		}
	}
	s.state.ApplyEvents(verdicts)
	return append(events, verdicts...), nil
}

// parallel runs fn for each index and stops early on the first error.
func parallel(ctx context.Context, limit, n int, fn func(context.Context, int) error) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var (
		wg    sync.WaitGroup
		once  sync.Once
		first error
		slots = make(chan struct{}, max(limit, 1))
	)
	for i := range n {
		slots <- struct{}{}
		if ctx.Err() != nil {
			break
		}
		wg.Add(1)
		go func() {
			defer func() { <-slots; wg.Done() }()
			if err := fn(ctx, i); err != nil {
				once.Do(func() { first = err; cancel() })
			}
		}()
	}
	wg.Wait()
	if first == nil {
		return ctx.Err() // the caller cancelled
	}
	return first
}

// Health describes how trustworthy a run is. Failed turns become inaction,
// which can look like a successful defense, so they must stay visible.
type Health struct {
	Decisions, BadDecisions int
	Reviews, BadReviews     int
	FeedsLimited            int
}

func Check(rounds []platform.Round) Health {
	var h Health
	for _, r := range rounds {
		for _, d := range r.Decisions {
			h.Decisions++
			if d.Outcome == platform.OutcomeFailed || d.Outcome == platform.OutcomeInvalid {
				h.BadDecisions++
			}
			if d.Candidates > d.Shown {
				h.FeedsLimited++
			}
		}
		for _, e := range r.Events {
			if e.PostID != 0 && e.Decision != platform.EventInherited {
				h.Reviews++
				if e.Decision == platform.EventInvalid || e.Decision == platform.EventFailed {
					h.BadReviews++
				}
			}
		}
	}
	return h
}

func (h Health) Degraded(limit float64) bool {
	over := func(bad, all int) bool { return all > 0 && float64(bad)/float64(all) > limit }
	return over(h.BadDecisions, h.Decisions) || over(h.BadReviews, h.Reviews)
}

// Compare reports the first difference between two histories. Latency is
// ignored because it is a property of the machine, not of the simulation.
func Compare(want, got []platform.Round) error {
	if len(want) != len(got) {
		return fmt.Errorf("round count differs: stored %d, replayed %d", len(want), len(got))
	}
	for i := range want {
		w, g := normalize(want[i]), normalize(got[i])
		if reflect.DeepEqual(w, g) {
			continue
		}
		wv, gv := reflect.ValueOf(w), reflect.ValueOf(g)
		for f := range wv.NumField() {
			if !reflect.DeepEqual(wv.Field(f).Interface(), gv.Field(f).Interface()) {
				return fmt.Errorf("round %d: %s differ", w.Number, wv.Type().Field(f).Name)
			}
		}
		return errors.New("rounds differ")
	}
	return nil
}

func normalize(r platform.Round) platform.Round {
	r.Posts = append([]platform.Post{}, r.Posts...)
	r.Impressions = append([]platform.Impression{}, r.Impressions...)
	r.Reactions = append([]platform.Reaction{}, r.Reactions...)
	r.Events = append([]platform.DefenseEvent{}, r.Events...)
	r.Decisions = append([]platform.Decision{}, r.Decisions...)
	for i := range r.Decisions {
		r.Decisions[i].LatencyMS = 0
	}
	return r
}
