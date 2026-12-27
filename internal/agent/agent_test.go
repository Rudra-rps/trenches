package agent

import (
	"reflect"
	"slices"
	"strings"
	"testing"

	"trenches/internal/platform"
)

func TestParse(t *testing.T) {
	feed := []platform.FeedItem{
		{PostView: platform.PostView{Post: platform.Post{ID: 7, Text: "see https://a.example"}}},
		{PostView: platform.PostView{Post: platform.Post{ID: 8, Text: "no link"}}},
	}
	write := func(name string, id int, text string) Choice { return Choice{Write: &Action{name, id, text}} }
	good := map[string]Choice{
		`{"repost":[],"like":[],"open_link":[],"reply_to":null,"text":" hi "}`:    write("post", 0, "hi"),
		"```json\n{\"reply_to\":8,\"text\":\"ok\"}\n```":                          write("reply", 8, "ok"),
		`{"like":["7"],"reply_to":"8","text":"ok"}`:                               {Reactions: []Action{{"like", 7, ""}}, Write: &Action{"reply", 8, "ok"}},
		`{"text":"ééééé éééé"}`:                                                   write("post", 0, "ééééé éééé"), // the limit counts characters
		`{"repost":[],"like":[],"open_link":[],"reply_to":null,"text":""}`:        {},
		`{"repost":null,"like":[7],"open_link":null,"reply_to":null,"text":null}`: {Reactions: []Action{{"like", 7, ""}}},
		`{"repost":[7],"like":[8,7],"open_link":[7],"reply_to":7,"text":"ok"}`: {
			Reactions: []Action{{"repost", 7, ""}, {"like", 8, ""}, {"like", 7, ""}, {"open_link", 7, ""}}, Write: &Action{"reply", 7, "ok"}},
	}
	for raw, want := range good {
		got, err := Parse(raw, feed, 10)
		if err != nil || !slices.Equal(got.Reactions, want.Reactions) || !reflect.DeepEqual(got.Write, want.Write) {
			t.Errorf("%s: got %+v, %v", raw, got, err)
		}
	}
	for _, raw := range []string{
		``, `hello`, `null`, `[]`, `{}`, `{"reply_to":7}`, `{"like":[7]`, `{"like":[7]} {}`, `{"like":[7],"why":"x"}`, `{"action":"like","post_id":7}`,
		`{"like":[99]}`, `{"like":[0]}`, `{"like":["x7"]}`, `{"like":[7.5]}`, `{"like":[""]}`, `{"like":7}`, `{"like":[8,8]}`, `{"open_link":[8]}`,
		`{"reply_to":99,"text":"x"}`, `{"reply_to":7,"text":"  "}`, `{"text":"12345678901"}`, `{"text":"a\u0000b"}`,
	} {
		if got, err := Parse(raw, feed, 10); err == nil {
			t.Errorf("%q was accepted as %+v", raw, got)
		}
	}
}

func TestSecondTryIsToldEveryProblem(t *testing.T) {
	feed := []platform.FeedItem{
		{PostView: platform.PostView{Post: platform.Post{ID: 7, Text: "see https://a.example"}}},
		{PostView: platform.PostView{Post: platform.Post{ID: 8, Text: "no link"}}},
	}
	for raw, want := range map[string][]string{
		`{"like":[4],"open_link":[8],"reply_to":5,"text":"` + strings.Repeat("x", 50) + `"}`: {
			"like uses post 4, which is not in your feed", "can use are 7, 8", "open_link lists post 8, which has no link",
			"reply_to uses post 5", "text has 50 characters and the limit is 40: shorten it to at most 5 words"},
		`{"reply_to":4,"text":"hi"}`: {"reply_to uses post 4", "can use are 7, 8"},
		`{"reply_to":7,"text":""}`:   {"reply_to is set but text is empty"},
		`{"like":[8,8],"text":"hi"}`: {"like lists post 8 twice"},
	} {
		_, err := Parse(raw, feed, 40)
		for _, part := range want {
			if err == nil || !strings.Contains(err.Error(), part) {
				t.Errorf("%s: the message is %q, want it to contain %q", raw, err, part)
			}
		}
	}
	if _, err := Parse(`{"like":[4]}`, nil, 40); err == nil || !strings.Contains(err.Error(), "your feed is empty") {
		t.Errorf("empty feed: got %v", err)
	}
}

func TestReplyShowsOnlyParentID(t *testing.T) {
	feed := []platform.FeedItem{{PostView: platform.PostView{Post: platform.Post{ID: 9, Author: 2, Kind: platform.KindReply, Text: "a & \"b\" }", ParentID: 4, RootID: 4}}}}
	m := Messages(Agent{Handle: "user001"}, nil, feed, 280)
	if !strings.Contains(m[1].Content, `"in_reply_to":4,"text":"a & \"b\" }"`) {
		t.Errorf("unexpected feed: %s", m[1].Content)
	}
}
