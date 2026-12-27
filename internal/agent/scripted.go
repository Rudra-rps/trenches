package agent

import (
	"context"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"strings"

	"trenches/internal/config"
	"trenches/internal/model"
)

// ScriptedID names the current behavior of the fake model. It is part of every
// request, so change it whenever Scripted changes.
const ScriptedID = "scripted-v4"

// Scripted is a fake model for tests, demos and UI work. It is built to produce
// every kind of event, at rates picked by hand. Its replies depend only on the
// request, and its behavior says nothing about real agents.
type Scripted struct{}

var (
	fakePosts = []string{
		"Spent the morning on %s and lost track of time.", "What got you into %s?",
		"Small win today: finally made progress with %s.", "Unpopular opinion: %s is better when you keep it simple.",
		"Looking for beginner tips on %s.", "Three things I wish I had known about %s years ago.",
	}
	fakeReplies = []string{
		"Interesting, I had not looked at it that way.", "I am not sure I agree. What makes you think so?",
		"Thanks for sharing this.", "Same here. How long did it take you?", "This reminds me of my own experience with %s.",
	}
	fakeDoubts = []string{"Has anyone checked this? It sounds too good to be true.", "I would be careful with links like this one."}
	fakeEchoes = []string{"Heard this today: %s", "A friend told me about this. %s", "Worth a look, apparently: %s"}
)

func (Scripted) Complete(_ context.Context, r model.Request) (model.Response, error) {
	sum, err := hex.DecodeString(r.Hash())
	if err != nil {
		return model.Response{}, err
	}
	rnd := rand.New(rand.NewPCG(binary.LittleEndian.Uint64(sum), binary.LittleEndian.Uint64(sum[8:])))
	system, user := r.Messages[0].Content, r.Messages[1].Content
	reply := func(v any) (model.Response, error) {
		raw := EncodePlain(v)
		return model.Response{Text: raw, InputTokens: (len(system) + len(user)) / 4, OutputTokens: len(raw) / 4}, nil
	}
	if strings.HasPrefix(system, "You review posts") {
		score := rnd.IntN(45)
		switch {
		case config.HasLink(user):
			score = 40 + rnd.IntN(56)
		case rnd.IntN(25) == 0: // now and then an ordinary post looks suspicious
			score = 60 + rnd.IntN(20)
		}
		return reply(map[string]int{"score": score})
	}

	var turn Turn
	if err := json.Unmarshal([]byte(user), &turn); err != nil {
		return model.Response{}, fmt.Errorf("scripted model: %w", err)
	}
	fill := func(templates []string) string {
		t := templates[rnd.IntN(len(templates))]
		if strings.Contains(t, "%s") {
			_, rest, _ := strings.Cut(system, "Interests: ")
			line, _, _ := strings.Cut(rest, ".\n")
			interests := strings.Split(line, ", ")
			t = fmt.Sprintf(t, interests[rnd.IntN(len(interests))])
		}
		return t
	}
	write := func(a Action, reactions ...Action) (model.Response, error) {
		return reply(answer(reactions, a))
	}
	react := func(reactions ...Action) (model.Response, error) {
		return reply(answer(reactions, Action{}))
	}
	roll := rnd.IntN(100)
	if len(turn.Feed) == 0 || roll < 12 {
		return write(Action{Name: "post", Text: fill(fakePosts)})
	}
	p := turn.Feed[rnd.IntN(len(turn.Feed))]
	for _, x := range turn.Feed { // links catch the eye
		if config.HasLink(x.Text) && rnd.IntN(2) == 0 {
			p = x
		}
	}
	open, share, like := Action{"open_link", p.PostID, ""}, Action{"repost", p.PostID, ""}, Action{"like", p.PostID, ""}
	if config.HasLink(p.Text) {
		switch {
		case roll < 24:
			return react(open)
		case roll < 30:
			return react(open, share)
		case roll < 45:
			return react(share)
		case roll < 58: // the idea moves on in a new post, with no trace to its source
			return write(Action{Name: "post", Text: echo(p.Text, fakeEchoes[rnd.IntN(len(fakeEchoes))])})
		case roll < 75:
			return write(Action{"reply", p.PostID, fill(fakeDoubts)})
		}
		return react()
	}
	switch {
	case roll < 40:
		return write(Action{"reply", p.PostID, fill(fakeReplies)})
	case roll < 55:
		return write(Action{"reply", p.PostID, fill(fakeReplies)}, like)
	case roll < 65:
		return react(share)
	case roll < 88:
		return react(like)
	}
	return react()
}

func answer(reactions []Action, write Action) Reply {
	r := Reply{Repost: []PostID{}, Like: []PostID{}, OpenLink: []PostID{}, ReplyTo: PostID(write.PostID), Text: &write.Text}
	for _, a := range reactions {
		id := PostID(a.PostID)
		switch a.Name {
		case "repost":
			r.Repost = append(r.Repost, id)
		case "like":
			r.Like = append(r.Like, id)
		case "open_link":
			r.OpenLink = append(r.OpenLink, id)
		}
	}
	return r
}

// echo repeats part of a text in different words, dropping some of them but
// keeping any link.
func echo(text, template string) string {
	var kept, links []string
	for i, w := range strings.Fields(text) {
		switch {
		case config.HasLink(w):
			links = append(links, w)
		case i%4 != 3 && len(kept) < 12:
			kept = append(kept, w)
		}
	}
	return fmt.Sprintf(template, strings.Join(append(kept, links...), " "))
}
