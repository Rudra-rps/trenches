// Package runner connects the simulation, the model and the database.
package runner

import (
	"context"
	"errors"
	"fmt"
	"time"

	"trenches/internal/agent"
	"trenches/internal/config"
	"trenches/internal/engine"
	"trenches/internal/model"
	"trenches/internal/platform"
	"trenches/internal/store"
)

const (
	networkRetries = 2
	retryBackoff   = time.Second
)

// Client returns the model client for a config, before caching.
func Client(c *config.Config) (model.Client, error) {
	m := c.Model
	if m.Endpoint == config.ScriptedEndpoint {
		if m.ID != agent.ScriptedID {
			return nil, fmt.Errorf("model.id for the scripted endpoint must be %q", agent.ScriptedID)
		}
		return agent.Scripted{}, nil
	}
	h, err := model.NewHTTP(m.Endpoint, time.Duration(m.TimeoutSeconds)*time.Second)
	if err != nil {
		return nil, err
	}
	return model.NewPacer(h, c.RateLimit, time.Minute), nil
}

type Options struct {
	Concurrency int
	CodeVersion string
	Log         func(format string, args ...any)
}

// Experiment runs or resumes every condition and seed.
func Experiment(ctx context.Context, st *store.Store, c *config.Config, client model.Client, o Options) error {
	unlock, err := st.Lock(ctx, c.Name)
	if err != nil {
		return err
	}
	defer unlock()
	aborted := 0
	for _, seed := range c.Seeds {
		for _, cond := range c.Conditions {
			run, err := st.EnsureRun(ctx, c, cond, seed, o.CodeVersion)
			if err != nil {
				return err
			}
			if run.Done() {
				o.Log("run %d  %s seed %d: already %s, skipped", run.ID, cond.Name, seed, run.Status)
				continue
			}
			status, err := one(ctx, st, run, c.Caps, client, o)
			if errors.Is(err, model.ErrBudget) {
				aborted++
				o.Log("run %d  %s seed %d: %v", run.ID, cond.Name, seed, err)
				continue
			}
			if err != nil {
				return fmt.Errorf("run %d (%s, seed %d): %w", run.ID, cond.Name, seed, err)
			}
			o.Log("run %d  %s seed %d: %s", run.ID, cond.Name, seed, status)
		}
	}
	if aborted > 0 {
		return fmt.Errorf("%d run(s) stopped at a spending cap", aborted)
	}
	return nil
}

func one(ctx context.Context, st *store.Store, run store.Run, caps config.Caps, client model.Client, o Options) (string, error) {
	history, err := st.LoadRounds(ctx, run.ID)
	if err != nil {
		return "", err
	}
	if err := st.SetStatus(ctx, run.ID, store.StatusRunning, "", engine.Check(history)); err != nil {
		return "", err
	}
	used, usedAll, err := st.Usage(ctx, run.ID)
	if err != nil {
		return "", err
	}
	c := run.Config
	cond, _ := c.Condition(run.Condition)
	rounds, runErr := engine.Run(ctx, engine.Params{
		Config: c, Condition: cond, Seed: run.Seed, Concurrency: o.Concurrency, History: history,
		Model: model.Cache{Store: st, Next: model.Retry{
			Next:    model.NewBudget(client, st.Ledger(run.ID), c.Model, caps, used, usedAll),
			Retries: networkRetries, Backoff: retryBackoff,
		}},
		Commit: func(ctx context.Context, r platform.Round) error { return st.CommitRound(ctx, run.ID, r) },
	})
	health := engine.Check(rounds)
	status, message := store.StatusCompleted, ""
	switch {
	case errors.Is(runErr, model.ErrBudget):
		status, message = store.StatusBudget, runErr.Error()
	case runErr != nil:
		status, message = store.StatusError, runErr.Error()
	case health.Degraded(c.MaxFailure):
		status = store.StatusDegraded
	}
	// Record the outcome even when the user interrupted the run.
	saveCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
	defer cancel()
	return status, errors.Join(runErr, st.SetStatus(saveCtx, run.ID, status, message, health))
}

// Replay re-runs a finished run from stored replies and checks every record.
func Replay(ctx context.Context, st *store.Store, id int64, concurrency int) error {
	run, err := st.Run(ctx, id)
	if err != nil {
		return err
	}
	if !run.Done() {
		return fmt.Errorf("run %d is %s; only finished runs can be replayed", id, run.Status)
	}
	if run.SimVersion != config.SimVersion {
		return fmt.Errorf("run %d was made by simulation version %d, this program is version %d", id, run.SimVersion, config.SimVersion)
	}
	stored, err := st.LoadRounds(ctx, id)
	if err != nil {
		return err
	}
	failed := map[string]string{}
	for _, r := range stored {
		for _, d := range r.Decisions {
			if d.Outcome == platform.OutcomeFailed {
				failed[d.RequestHash] = d.Error
			}
		}
		for _, e := range r.Events {
			if e.Decision == platform.EventFailed {
				failed[e.RequestHash] = e.Reason
			}
		}
	}
	cond, _ := run.Config.Condition(run.Condition)
	got, err := engine.Run(ctx, engine.Params{
		Config: run.Config, Condition: cond, Seed: run.Seed, Concurrency: concurrency,
		Model:  model.Cache{Store: st, Failed: failed},
		Commit: func(context.Context, platform.Round) error { return nil },
	})
	if err != nil {
		return err
	}
	return engine.Compare(stored, got)
}
