// Command trenches runs simulated social networks of AI agents.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"os/signal"
	"path/filepath"
	"runtime/debug"
	"strconv"
	"strings"
	"text/tabwriter"

	"trenches/internal/config"
	"trenches/internal/runner"
	"trenches/internal/store"
)

const usage = `Usage:
  trenches validate <config.json>              check a file and show its maximum size
  trenches run [-concurrency N] <config.json>  run or resume every condition and seed
  trenches status <experiment>                 list runs and failure rates
  trenches replay <run-id>                     re-run from stored replies and compare
  trenches export [-out DIR] <experiment>      write tables as CSV files
`

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	err := loadEnv(".env")
	if err == nil {
		err = run(ctx, os.Args[1:])
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

// loadEnv reads NAME=value lines from an optional file. Variables that are
// already set win. Errors never repeat the line, which may hold a key.
func loadEnv(path string) error {
	raw, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	for i, line := range strings.Split(strings.TrimPrefix(string(raw), "\uFEFF"), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		name, value, ok := strings.Cut(line, "=")
		if !ok {
			return fmt.Errorf("%s line %d is not NAME=value", path, i+1)
		}
		name, value = strings.TrimSpace(name), strings.Trim(strings.TrimSpace(value), `"'`)
		if _, set := os.LookupEnv(name); !set {
			if err := os.Setenv(name, value); err != nil {
				return fmt.Errorf("%s line %d has an invalid name", path, i+1)
			}
		}
	}
	return nil
}

func run(ctx context.Context, args []string) error {
	if len(args) == 0 {
		fmt.Fprint(os.Stderr, usage)
		return fmt.Errorf("no command given")
	}
	cmd := args[0]
	flags := flag.NewFlagSet(cmd, flag.ContinueOnError)
	concurrency, out := new(int), new(string)
	switch cmd {
	case "run":
		concurrency = flags.Int("concurrency", 4, "model calls at once")
	case "export":
		out = flags.String("out", "", "output folder (default exports/<experiment>)")
	case "validate", "status", "replay":
	default:
		fmt.Fprint(os.Stderr, usage)
		return fmt.Errorf("unknown command %q", cmd)
	}
	if err := flags.Parse(args[1:]); err != nil {
		return err
	}
	if flags.NArg() != 1 {
		fmt.Fprint(os.Stderr, usage)
		return fmt.Errorf("%s takes exactly one argument", cmd)
	}
	arg := flags.Arg(0)

	var c *config.Config
	if cmd == "validate" || cmd == "run" {
		var err error
		if c, err = config.Load(arg); err != nil {
			return err
		}
		first, worst := c.MaxCalls()
		fmt.Printf("%s: %d runs, at most %d first-attempt model calls (%d with every retry)\n",
			c.Name, len(c.Conditions)*len(c.Seeds), first, worst)
		fmt.Printf("caps: %d calls per run, %d for the experiment\n", c.Caps.Run.Calls, c.Caps.Experiment.Calls)
		if c.Model.Endpoint == config.ScriptedEndpoint {
			fmt.Println("note: scripted fake model; results say nothing about real agents")
		}
		if cmd == "validate" {
			return nil
		}
	}

	st, err := store.Open(ctx, os.Getenv("TRENCHES_DATABASE_URL"))
	if err != nil {
		return err
	}
	defer st.Close()
	switch cmd {
	case "run":
		client, err := runner.Client(c)
		if err != nil {
			return err
		}
		runErr := runner.Experiment(ctx, st, c, client, runner.Options{Concurrency: *concurrency, CodeVersion: version(),
			Log: func(f string, a ...any) { fmt.Printf(f+"\n", a...) }})
		if err := status(context.WithoutCancel(ctx), st, c.Name); err != nil {
			return err
		}
		return runErr
	case "status":
		return status(ctx, st, arg)
	case "replay":
		id, err := strconv.ParseInt(arg, 10, 64)
		if err != nil {
			return fmt.Errorf("run ID must be a number")
		}
		if err := runner.Replay(ctx, st, id, 4); err != nil {
			return fmt.Errorf("replay of run %d: %w", id, err)
		}
		fmt.Printf("run %d replayed exactly, with no model calls\n", id)
		return nil
	default: // export
		if *out == "" {
			*out = filepath.Join("exports", filepath.Base(arg))
		}
		if err := status(ctx, st, arg); err != nil {
			return err
		}
		if err := st.Export(ctx, arg, *out); err != nil {
			return err
		}
		if err := markFake(ctx, st, arg, *out); err != nil {
			return err
		}
		fmt.Println("wrote", *out)
		return nil
	}
}

// markFake leaves a warning next to exported tables that hold made-up results.
func markFake(ctx context.Context, st *store.Store, experiment, dir string) error {
	path := filepath.Join(dir, "FAKE_DATA.txt")
	runs, err := st.Runs(ctx, experiment)
	if err != nil {
		return err
	}
	for _, r := range runs {
		if r.Config.Model.Endpoint == config.ScriptedEndpoint {
			return os.WriteFile(path, []byte("These tables include runs made by a scripted fake model.\nThe results are made up. Never report them as findings.\n"), 0o644)
		}
	}
	if err := os.Remove(path); !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	return nil
}

func status(ctx context.Context, st *store.Store, experiment string) error {
	runs, err := st.Runs(ctx, experiment)
	if err != nil {
		return err
	}
	if len(runs) == 0 {
		return fmt.Errorf("no runs found for experiment %q", experiment)
	}
	pct := func(part, all int) string {
		if all == 0 {
			return "-"
		}
		return fmt.Sprintf("%.1f%%", 100*float64(part)/float64(all))
	}
	w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(w, "\nrun\tmodel\tcondition\tseed\tstatus\tturns\tposts\tidle turns\tfailed turns\tfailed reviews\tfeed limit applied\tmodel calls")
	for _, r := range runs {
		h := r.Health
		name := r.Config.Model.ID
		if r.Config.Model.Endpoint == config.ScriptedEndpoint {
			name = "FAKE DATA"
		}
		fmt.Fprintf(w, "%d\t%s\t%s\t%d\t%s\t%d\t%d\t%s\t%s\t%s\t%s\t%d\n", r.ID, name, r.Condition, r.Seed, r.Status, h.Decisions, r.Posts, pct(r.Idle, h.Decisions),
			pct(h.BadDecisions, h.Decisions), pct(h.BadReviews, h.Reviews), pct(h.FeedsLimited, h.Decisions), r.Calls)
	}
	return w.Flush()
}

func version() string {
	v := "dev"
	if info, ok := debug.ReadBuildInfo(); ok {
		for _, s := range info.Settings {
			switch {
			case s.Key == "vcs.revision":
				v = s.Value
			case s.Key == "vcs.modified" && s.Value == "true":
				v += "-modified"
			}
		}
	}
	return v
}
