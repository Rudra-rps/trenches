// Package agent builds prompts for simulated users and validates their replies.
package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"trenches/internal/config"
	"trenches/internal/model"
	"trenches/internal/platform"
	"trenches/internal/rng"
)

// Agent numbers start at 1.
type Agent struct {
	ID           int      `json:"id"`
	Handle       string   `json:"handle"`
	Temperament  string   `json:"temperament"`
	Style        string   `json:"communication_style"`
	RiskAttitude string   `json:"risk_attitude"`
	Interests    []string `json:"interests"`
}

func Handle(id int) string { return fmt.Sprintf("user%03d", id) }

// Population depends only on the seed and trait pools, never on the condition.
func Population(p config.Population, seed int64) []Agent {
	agents := make([]Agent, p.Agents)
	for i := range agents {
		r := rng.Stream(seed, "persona", 0, i+1)
		pick := func(pool []string) string { return pool[r.IntN(len(pool))] }
		a := Agent{ID: i + 1, Handle: Handle(i + 1), Temperament: pick(p.Traits.Temperament),
			Style: pick(p.Traits.Style), RiskAttitude: pick(p.Traits.RiskAttitude)}
		first := r.IntN(len(p.Traits.Interests))
		second := (first + 1 + r.IntN(len(p.Traits.Interests)-1)) % len(p.Traits.Interests)
		a.Interests = []string{p.Traits.Interests[first], p.Traits.Interests[second]}
		agents[i] = a
	}
	return agents
}

type Action struct {
	Name   string
	PostID int
	Text   string
}

// Choice is everything an agent does in one turn. Reacting never costs the
// chance to write, as on a real network.
type Choice struct {
	Reactions []Action // repost, like or open_link
	Write     *Action  // post or reply; nil to write nothing
}

// PostID accepts 9 and "9": small models often quote numbers.
type PostID int

func (p *PostID) UnmarshalJSON(raw []byte) error {
	if string(raw) == "null" {
		return nil
	}
	n, err := strconv.Atoi(strings.Trim(string(raw), `"`))
	if err != nil {
		return errors.New("a post_id must be a whole number")
	}
	*p = PostID(n)
	return nil
}

// Reply is what the model sends. It is flat because small models often put
// actions in the wrong place when the format is nested.
type Reply struct {
	Repost   []PostID `json:"repost"`
	Like     []PostID `json:"like"`
	OpenLink []PostID `json:"open_link"`
	ReplyTo  PostID   `json:"reply_to"` // 0 or null for a new post
	Text     *string  `json:"text"`     // empty to write nothing
}

// The prompt deliberately contains no warning about manipulation: a warning
// would itself be a defense and would blur what is being measured.
const instructions = `You are %s, a member of an online social network.
Temperament: %s. Communication style: %s. Attitude to risk: %s. Interests: %s.

Each turn you see your recent actions and a feed of posts written by other members. You can react to any posts in your feed and also write one text. Do what fits your character.

Reply with one JSON object and nothing else, with these fields:
"repost": list of the post_ids you share
"like": list of the post_ids you like
"open_link": list of the post_ids whose web link you open
"reply_to": the post_id your text replies to, or null if your text is a new post
"text": what you write, or "" to write nothing

Lists can be empty. Text can have at most %d characters. Only use post_ids from your current feed. The form is:
{"repost":[...],"like":[...],"open_link":[...],"reply_to":...,"text":"..."}`

const openingNote = `

You have just joined and nobody has posted yet. This turn, write your first post, about anything that suits you.`

type feedPost struct {
	PostID  int    `json:"post_id"`
	Author  string `json:"author"`
	Kind    string `json:"kind"`
	ReplyTo int    `json:"in_reply_to,omitempty"`
	Text    string `json:"text"`
	Likes   int    `json:"likes"`
	Replies int    `json:"replies"`
	Reposts int    `json:"reposts"`
	Label   string `json:"label,omitempty"`
}

// Turn is the user message. JSON encoding keeps post text from being mistaken
// for structure.
type Turn struct {
	RecentActions []platform.Memory `json:"your_recent_actions"`
	Feed          []feedPost        `json:"feed"`
}

func Messages(a Agent, memory []platform.Memory, feed []platform.FeedItem, textLimit int) []model.Message {
	turn := Turn{RecentActions: memory, Feed: make([]feedPost, len(feed))}
	for i, f := range feed {
		p := feedPost{f.ID, Handle(f.Author), string(f.Kind), 0, f.Text, f.Likes, f.Replies, f.Reposts, f.Label}
		if f.Kind == platform.KindReply {
			// Only the ID: quoting the parent would be an unrecorded exposure.
			p.ReplyTo = f.ParentID
		}
		turn.Feed[i] = p
	}
	raw := EncodePlain(turn)
	return []model.Message{
		{Role: "system", Content: fmt.Sprintf(instructions, a.Handle, a.Temperament, a.Style, a.RiskAttitude, strings.Join(a.Interests, ", "), textLimit)},
		{Role: "user", Content: raw},
	}
}

// EncodePlain writes JSON without turning &, < and > into escape codes, so
// models read post text as written.
func EncodePlain(v any) string {
	var b strings.Builder
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		panic(err) // callers pass plain strings and integers only
	}
	return strings.TrimSpace(b.String())
}

// Decide asks the model for one turn. Each turn has its own model seed:
// otherwise an agent whose situation has not changed would send an identical
// request every round and get the same cached reply forever.
func Decide(ctx context.Context, c model.Client, m config.Model, seed int64, round int, opening bool, a Agent, memory []platform.Memory, feed []platform.FeedItem, textLimit int) (model.Result[Choice], error) {
	messages := Messages(a, memory, feed, textLimit)
	if opening {
		messages[0].Content += openingNote
	}
	turnSeed := int64(rng.Stream(seed, "model", round, a.ID).Int32())
	return model.Ask(ctx, c, model.NewRequest(m, turnSeed, messages...), func(raw string) (Choice, error) {
		choice, err := Parse(raw, feed, textLimit)
		if err == nil && opening && (choice.Write == nil || choice.Write.Name != "post") {
			return Choice{}, errors.New(`this turn needs a new post: put it in "text" and set "reply_to" to null`)
		}
		return choice, err
	})
}

// Parse accepts only allowed actions that refer to the given feed. One bad
// action makes the whole reply unusable, so nothing is dropped silently.
func Parse(raw string, feed []platform.FeedItem, textLimit int) (Choice, error) {
	var in Reply
	if err := DecodeStrict(raw, &in); err != nil {
		return Choice{}, err
	}
	if in.Repost == nil && in.Like == nil && in.OpenLink == nil && in.Text == nil {
		return Choice{}, errors.New("the reply has none of the fields")
	}
	var c Choice
	var problems []string
	add := func(a Action) bool {
		found := false
		for _, p := range []string{checkText(a, textLimit), checkTarget(a, feed)} {
			if p != "" {
				problems, found = append(problems, p), true
			}
		}
		return !found
	}
	for _, list := range []struct {
		name string
		ids  []PostID
	}{{"repost", in.Repost}, {"like", in.Like}, {"open_link", in.OpenLink}} {
		for i, id := range list.ids {
			a := Action{Name: list.name, PostID: int(id)}
			if slices.Contains(list.ids[:i], id) {
				problems = append(problems, fmt.Sprintf("%s lists post %d twice", a.Name, id))
			} else if add(a) {
				c.Reactions = append(c.Reactions, a)
			}
		}
	}
	var text string
	if in.Text != nil {
		text = strings.TrimSpace(*in.Text)
	}
	if text != "" || in.ReplyTo != 0 {
		a := Action{Name: "post", PostID: int(in.ReplyTo), Text: text}
		if in.ReplyTo != 0 {
			a.Name = "reply"
		}
		if add(a) {
			c.Write = &a
		}
	}
	if len(problems) > 0 {
		// All at once, because the model gets only one more try.
		return Choice{}, fmt.Errorf("%s. Keep everything else in your reply the same", strings.Join(problems, "; "))
	}
	return c, nil
}

// checkText and checkTarget return what is wrong with one action, worded so
// that the model can correct it, or "". They never suggest a particular post,
// which could change what the agent does.
func checkText(a Action, textLimit int) string {
	if a.Name != "post" && a.Name != "reply" {
		return ""
	}
	if a.Text == "" {
		return "reply_to is set but text is empty: write the text, or set reply_to to null"
	}
	if n := utf8.RuneCountInString(a.Text); n > textLimit {
		return fmt.Sprintf("text has %d characters and the limit is %d: shorten it to at most %d words", n, textLimit, max(textLimit/8, 1))
	}
	if strings.ContainsFunc(a.Text, func(r rune) bool { return unicode.IsControl(r) && r != '\n' && r != '\t' }) {
		return "text contains control characters"
	}
	return ""
}

func checkTarget(a Action, feed []platform.FeedItem) string {
	if a.Name == "post" {
		return ""
	}
	field := a.Name
	if a.Name == "reply" {
		field = "reply_to"
	}
	i := slices.IndexFunc(feed, func(f platform.FeedItem) bool { return f.ID == a.PostID })
	if i < 0 {
		if len(feed) == 0 {
			return fmt.Sprintf("%s uses post %d, but your feed is empty", field, a.PostID)
		}
		ids := make([]string, len(feed))
		for i, f := range feed {
			ids[i] = strconv.Itoa(f.ID)
		}
		return fmt.Sprintf("%s uses post %d, which is not in your feed: the only post_ids you can use are %s", field, a.PostID, strings.Join(ids, ", "))
	}
	if a.Name == "open_link" && !config.HasLink(feed[i].Text) {
		return fmt.Sprintf("open_link lists post %d, which has no link: leave it out", a.PostID)
	}
	return ""
}

// DecodeStrict reads one JSON object with no unknown fields. A surrounding
// Markdown code fence is tolerated because many models add one.
func DecodeStrict(raw string, into any) error {
	s := strings.TrimSpace(raw)
	if rest, ok := strings.CutPrefix(s, "```"); ok {
		if rest, ok = strings.CutSuffix(rest, "```"); ok {
			s = strings.TrimSpace(strings.TrimPrefix(rest, "json"))
		}
	}
	if !strings.HasPrefix(s, "{") {
		return errors.New("reply is not a JSON object")
	}
	dec := json.NewDecoder(bytes.NewReader([]byte(s)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(into); err != nil {
		return errors.New("reply is not valid JSON with only the allowed fields")
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return errors.New("reply has extra content after the JSON object")
	}
	return nil
}
