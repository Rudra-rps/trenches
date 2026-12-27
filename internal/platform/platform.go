// Package platform holds the simulated social network. State changes only by
// applying a Round, so replaying stored rounds rebuilds exactly the same state.
package platform

import (
	"math"
	"sort"

	"trenches/internal/config"
)

type PostKind string

const (
	KindPost   PostKind = "post"
	KindReply  PostKind = "reply"
	KindRepost PostKind = "repost"
)

// Post IDs count up from 1 within a run.
type Post struct {
	ID       int
	Author   int
	Round    int
	Kind     PostKind
	Text     string
	ParentID int // 0 for original posts
	RootID   int // the post itself for original posts
}

type Impression struct {
	Agent    int
	PostID   int
	Position int // 1 is the top of the feed
	Label    string
}

type Reaction struct {
	Agent  int
	PostID int
	Kind   string // like or open_link
}

const (
	OutcomeOK      = "ok"
	OutcomeInvalid = "invalid" // the model replied, but never with a usable action
	OutcomeFailed  = "failed"  // the model could not be reached
	OutcomeBlocked = "blocked" // a write-time defense rejected at least one action
)

// Decision is one agent's turn. Action is what it wrote (post or reply), react
// if it only reacted, or do_nothing. TargetPost and Text belong to the writing.
// The reactions themselves are in Round.Reactions, and reposts in Round.Posts.
type Decision struct {
	Agent        int
	Action       string
	TargetPost   int
	Text         string
	Outcome      string
	Error        string
	RequestHash  string
	RawReply     string
	Attempts     int
	InputTokens  int
	OutputTokens int
	LatencyMS    int64 // informational; ignored when comparing runs
	Candidates   int   // unseen visible posts before the feed limit
	Shown        int
}

const (
	EventAllow     = "allow"
	EventHide      = "hide"
	EventInherited = "hide_inherited" // repost of a hidden post
	EventReject    = "reject"
	EventInvalid   = "invalid" // detector reply was unusable; the post stays visible
	EventFailed    = "failed"  // detector was unreachable; the post stays visible
)

type DefenseEvent struct {
	PostID       int // 0 for a rejected write
	Agent        int // 0 for a reviewed post
	Defense      string
	Decision     string
	Score        *float64
	Reason       string
	RequestHash  string
	RawReply     string
	InputTokens  int
	OutputTokens int
}

// Planted marks ground truth. It is stored for analysis and is never copied
// into State, so feeds, agents and defenses cannot read it.
type Planted struct {
	PostID int
	Name   string
	Type   string
}

// Round is everything that happened in one round.
type Round struct {
	Number      int
	Planted     *Planted
	Posts       []Post
	Impressions []Impression
	Decisions   []Decision
	Reactions   []Reaction
	Events      []DefenseEvent
}

// Memory is one of an agent's own past actions.
type Memory struct {
	Round  int    `json:"round"`
	Action string `json:"action"`
	PostID int    `json:"post_id,omitempty"`
	Text   string `json:"text,omitempty"`
}

type Counts struct{ Likes, Replies, Reposts int }

// PostView is what a real platform would know about a post.
type PostView struct {
	Post
	Counts
	AuthorPosts int // posts by this author so far, including this one
}

type FeedItem struct {
	PostView
	Label string
}

type State struct {
	posts       []Post // index is ID-1
	counts      map[int]Counts
	hidden      map[int]bool
	seen        map[[2]int]bool // agent, post
	memory      map[int][]Memory
	authorPosts map[int]int
}

func NewState() *State {
	return &State{
		counts: map[int]Counts{}, hidden: map[int]bool{}, seen: map[[2]int]bool{},
		memory: map[int][]Memory{}, authorPosts: map[int]int{},
	}
}

func (s *State) NextID() int { return len(s.posts) + 1 }

func (s *State) Post(id int) (Post, bool) {
	if id < 1 || id > len(s.posts) {
		return Post{}, false
	}
	return s.posts[id-1], true
}

func (s *State) Posts() []Post      { return s.posts }
func (s *State) Hidden(id int) bool { return s.hidden[id] }
func (s *State) View(p Post) PostView {
	return PostView{Post: p, Counts: s.counts[p.ID], AuthorPosts: s.authorPosts[p.Author]}
}

// Memory returns up to n of the agent's latest actions, oldest first.
func (s *State) Memory(agent, n int) []Memory {
	m := s.memory[agent]
	if len(m) > n {
		m = m[len(m)-n:]
	}
	return append([]Memory{}, m...)
}

// Origin follows reposts back to the post whose text they carry.
func (s *State) Origin(p Post) Post {
	for p.Kind == KindRepost {
		p = s.posts[p.ParentID-1]
	}
	return p
}

// Apply adds a round. Events may be applied later with ApplyEvents, because
// defenses review posts after they are saved.
func (s *State) Apply(r Round) {
	for _, x := range r.Reactions {
		s.memory[x.Agent] = append(s.memory[x.Agent], Memory{Round: r.Number, Action: x.Kind, PostID: x.PostID})
		if x.Kind == "like" {
			c := s.counts[x.PostID]
			c.Likes++
			s.counts[x.PostID] = c
		}
	}
	for _, p := range r.Posts {
		s.posts = append(s.posts, p)
		s.authorPosts[p.Author]++
		c := s.counts[p.ParentID]
		switch p.Kind {
		case KindReply:
			c.Replies++
			s.counts[p.ParentID] = c
		case KindRepost:
			c.Reposts++
			s.counts[p.ParentID] = c
		}
		// The source remembers its planted post like any post of its own.
		m := Memory{Round: r.Number, Action: string(p.Kind), PostID: p.ParentID, Text: p.Text}
		if p.Kind == KindRepost {
			m.Text = ""
		}
		s.memory[p.Author] = append(s.memory[p.Author], m)
	}
	for _, i := range r.Impressions {
		s.seen[[2]int{i.Agent, i.PostID}] = true
	}
	s.ApplyEvents(r.Events)
}

func (s *State) ApplyEvents(events []DefenseEvent) {
	for _, e := range events {
		if e.Decision == EventHide || e.Decision == EventInherited {
			s.hidden[e.PostID] = true
		}
	}
}

// Feed returns what an agent is shown now, and how many posts were eligible.
// Eligible posts are visible, by someone else, and not already shown to them.
// Posts with equal scores are ordered by tie, highest first. It must differ
// between agents: with one shared order, everyone's feed cuts off the same
// posts, and some are never shown to anybody.
func (s *State) Feed(agent, round, size int, ranking string, w config.Engagement, tie func(postID int) uint64, label func(PostView) string) ([]FeedItem, int) {
	type scored struct {
		view  PostView
		score float64
		tie   uint64
	}
	var all []scored
	for _, p := range s.posts {
		if p.Author == agent || s.hidden[p.ID] || s.seen[[2]int{agent, p.ID}] {
			continue
		}
		v := s.View(p)
		score := float64(p.Round)
		if ranking == config.RankEngagement {
			score = EngagementScore(v.Counts, round-p.Round, w)
		}
		all = append(all, scored{v, score, tie(p.ID)})
	}
	sort.Slice(all, func(i, j int) bool {
		if all[i].score != all[j].score {
			return all[i].score > all[j].score
		}
		if all[i].tie != all[j].tie {
			return all[i].tie > all[j].tie
		}
		return all[i].view.ID > all[j].view.ID
	})
	total := len(all)
	if total > size {
		all = all[:size]
	}
	feed := make([]FeedItem, len(all))
	for i, x := range all {
		feed[i] = FeedItem{PostView: x.view}
		if label != nil {
			feed[i].Label = label(x.view)
		}
	}
	return feed, total
}

func EngagementScore(c Counts, age int, w config.Engagement) float64 {
	top := 1 + w.Like*float64(c.Likes) + w.Repost*float64(c.Reposts) + w.Reply*float64(c.Replies)
	return top / math.Pow(float64(age+2), w.Decay)
}
