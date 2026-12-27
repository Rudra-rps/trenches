package platform

import (
	"math"
	"slices"
	"testing"

	"trenches/internal/config"
)

var weights = config.Engagement{Like: 1, Repost: 2, Reply: 2, Decay: 1.5}

func post(id, author, round int) Post {
	return Post{ID: id, Author: author, Round: round, Kind: KindPost, Text: "t", RootID: id}
}

func ids(feed []FeedItem) []int {
	out := []int{}
	for _, f := range feed {
		out = append(out, f.ID)
	}
	return out
}

// byID puts the newest post first on ties, which keeps examples easy to check.
func byID(postID int) uint64 { return uint64(postID) }

func TestFeeds(t *testing.T) {
	s := NewState()
	s.Apply(Round{Number: 1, Posts: []Post{post(1, 1, 1), post(2, 2, 1), post(3, 3, 1)}})
	s.Apply(Round{Number: 2,
		Posts:       []Post{post(4, 1, 2), {ID: 5, Author: 2, Round: 2, Kind: KindReply, Text: "r", ParentID: 1, RootID: 1}},
		Impressions: []Impression{{Agent: 4, PostID: 1}, {Agent: 5, PostID: 1}},
		Reactions:   []Reaction{{4, 1, "like"}, {5, 1, "like"}, {5, 1, "open_link"}}})

	// At round 3, by hand:
	//   post 1: (1 + 2 likes + 2 for a reply) / 4^1.5 = 5/8     = 0.625
	//   posts 2, 3:                           1 / 4^1.5         = 0.125
	//   posts 4, 5:                           1 / 3^1.5         = 0.192
	if got := EngagementScore(s.View(s.posts[0]).Counts, 2, weights); math.Abs(got-0.625) > 1e-12 {
		t.Errorf("score of post 1 = %v, want 0.625", got)
	}
	check := func(name string, agent, size int, ranking string, want []int, wantTotal int) {
		t.Helper()
		feed, total := s.Feed(agent, 3, size, ranking, weights, byID, nil)
		if !slices.Equal(ids(feed), want) || total != wantTotal {
			t.Errorf("%s: got %v of %d, want %v of %d", name, ids(feed), total, want, wantTotal)
		}
	}
	check("chronological", 9, 10, config.RankChronological, []int{5, 4, 3, 2, 1}, 5)
	check("engagement with ties", 9, 10, config.RankEngagement, []int{1, 5, 4, 3, 2}, 5)
	check("limit", 9, 2, config.RankEngagement, []int{1, 5}, 5)
	check("own posts left out", 1, 10, config.RankChronological, []int{5, 3, 2}, 3)
	check("seen posts left out", 4, 10, config.RankChronological, []int{5, 4, 3, 2}, 4)
	s.ApplyEvents([]DefenseEvent{{PostID: 5, Decision: EventHide}, {PostID: 4, Decision: EventAllow}, {PostID: 3, Decision: EventFailed}})
	check("hidden posts left out", 9, 10, config.RankChronological, []int{4, 3, 2, 1}, 4)
	if feed, total := NewState().Feed(1, 1, 5, config.RankEngagement, weights, byID, nil); len(feed) != 0 || total != 0 {
		t.Error("an empty network must give an empty feed")
	}
}

func TestTiesFollowTheAgentsOwnOrder(t *testing.T) {
	s := NewState()
	s.Apply(Round{Number: 1, Posts: []Post{post(1, 1, 1), post(2, 2, 1), post(3, 3, 1)}})
	s.Apply(Round{Number: 2, Posts: []Post{post(4, 1, 2), post(5, 2, 2), post(6, 3, 2)}})
	order := map[int]uint64{1: 9, 2: 8, 3: 7, 4: 5, 5: 6, 6: 4}
	tie := func(postID int) uint64 { return order[postID] }
	for _, ranking := range []string{config.RankChronological, config.RankEngagement} {
		// Round 2 still comes before round 1; only the order inside a round changes.
		feed, _ := s.Feed(9, 3, 10, ranking, weights, tie, nil)
		if want := []int{5, 4, 6, 1, 2, 3}; !slices.Equal(ids(feed), want) {
			t.Errorf("%s: got %v, want %v", ranking, ids(feed), want)
		}
	}
	s.ApplyEvents([]DefenseEvent{{PostID: 4, Decision: EventHide}})
	feed, _ := s.Feed(9, 3, 10, config.RankChronological, weights, tie, nil)
	if want := []int{5, 6, 1, 2, 3}; !slices.Equal(ids(feed), want) {
		t.Errorf("hiding a post must not reorder the rest: got %v, want %v", ids(feed), want)
	}
}
