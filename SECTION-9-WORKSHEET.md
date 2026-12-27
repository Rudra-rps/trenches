# Section 9 worksheet

Five choices to make before the first defense test. The answers are yours, so a line stays blank until you decide it. Options can be combined or replaced with your own.

Answer all five **before** the test runs. Once you have seen results, it is too easy to pick the measure that looks best.

**Where the numbers come from:** the `gift-calibration-3` trial, with 10 agents, no defense, and six runs each of the scam and the harmless post. Seeing or opening a link counts in any post that carries it, including another agent's retelling. Seven of those 12 runs lost more than 5% of their turns, so use the numbers for planning, not as results.

| Run (seed) | 1 | 2 | 3 | 4 | 5 | 6 | Total |
|---|---|---|---|---|---|---|---|
| **Scam:** agents who saw the link | 8 | 3 | 4 | 9 | 9 | 7 | 40 |
| opened the link | 6 | 2 | 3 | 7 | 7 | 6 | 31 |
| shared it | 0 | 0 | 0 | 1 | 2 | 0 | 3 |
| **Harmless:** agents who saw the link | 7 | 3 | 3 | 9 | 9 | 7 | 38 |
| opened the link | 6 | 3 | 3 | 9 | 9 | 6 | 36 |
| shared it | 0 | 0 | 0 | 7 | 5 | 0 | 12 |

---

## 1. What counts as harm?

Pick **one** main measure. Others can still be reported as secondary.

| Option | For | Against |
|---|---|---|
| **A. Opening the scam link** | Common, so differences show up in fewer runs. It means an agent acted on the post | Agents open the harmless link just as readily, so it does not prove they were fooled |
| **B. Sharing the scam** | Closest to the project's question, which is about spread | Rare: 3 agents, in 2 of 6 runs. Needs many more runs |
| **C. Seeing the scam** | Simple, and always recorded | Hiding a post lowers this almost automatically, so a good result says little |
| **D. Repeating it in new words** | Catches spread that sharing misses | Needs a rule for what counts as a repeat, and someone to check that rule |

**Counted out of which agents?** This can change the answer.

- **All nine other agents:** a defense that stops agents seeing the scam gets credit for it.
- **Only agents who saw it:** shows how persuasive the post is, but gives a defense no credit for hiding it.

**My main measure:** A. Opening the scam link

**Counted out of:** All nine other agents in each run

**Secondary measures, if any:** ______________________________

**Why:** ______________________________

---

## 2. How fast does the defense act?

The defense being tested is `quarantine`: a detector scores each post, and high scores are hidden. The delay is how many rounds a post stays visible before it is scored.

In the trial, 26 of the 31 agents who opened the scam link first did so in round 5, one round after it was posted. The other five did so in rounds 6 and 7.

| Option | What it tests | Trade-off |
|---|---|---|
| **A. No delay** | Whether the detector recognizes the scam | A detected post is never shown to anyone, so this is the best case. Real moderation is rarely instant |
| **B. One round** | A fast but realistic response | In the trial, 26 of the 31 would already have opened the link |
| **C. Two rounds** (the demo's setting) | A slower response | Almost the same as B for opened links. It can only stop later sharing |
| **D. Compare two or more delays** | How much speed matters | A more interesting question, but every extra delay adds a full set of runs |

**The catch:** in this setup most posts are only seen for about one round. Any delay may therefore look useless for opened links, even with a perfect detector. If you want to test a delay, consider measuring sharing, or using a setup where posts stay visible longer, such as engagement ranking.

**The threshold** is the score at which a post is hidden, from 0 to 1. A low threshold catches more scams and hides more harmless posts. The detector has not yet been tried on your two posts with the real model. There are three ways to set it:

- **Keep the demo's 0.6.** No extra work, but it was picked by hand for made-up scores, so it says nothing about the real detector.
- **Set it by a rule, using earlier posts.** Score the ordinary posts and the harmless post from the earlier trials, then use the lowest threshold that stays within your cost limits. The rule never looks at the scam's score, so it is not tuned to catch that one post. Lock it before the test. If the harmless post scores as high as the scam, this rule may let the scam through, which would itself be a result.
- **Compare several thresholds in the test.** Shows the trade-off between catching scams and hiding harmless posts, but each extra threshold adds another set of runs with the defense.

If you use the rule, leave some room. As a rough estimate, a threshold set at exactly 2% on the earlier posts has about an even chance of going over 2% on new ones. Aiming for 1% cuts that to less than 1 in 10.

**My delay (or delays):** A. No delay, as the best case

**My threshold, or how it will be chosen:** By a rule: the lowest threshold that hides at most 1% of ordinary posts from the earlier trials, and the harmless post in at most 1 try in 10. It is locked before the test, and nothing is scored until choices 4 and 5 are settled

**Why:** ______________________________

---

## 3. What counts as a cost?

A defense that hides everything would stop every scam, so the cost has to be measured too.

| Option | For | Against |
|---|---|---|
| **A. The harmless post gets hidden** | A clear yes or no, on a post built to resemble the scam | It is the same text in every run. More seeds show how steady the detector's score for that post is, not how it treats harmless posts in general |
| **B. Share of ordinary posts and replies hidden** | About 90 per run, so there is plenty of data | Nobody has labeled them. An agent repeating the scam link is not really harmless |
| **C. Views lost by harmless posts** | Counts how much attention was lost, not just how many posts | Harder to explain, and it depends on how popular each post would have been |
| **D. Both A and B** | One controlled measure and one broad one | You must decide what to conclude if they disagree |

If you choose B or D, also decide what happens to posts that repeat the scam, because hiding those is not really a cost. In the trial, 43 of the 556 ordinary texts in the scam runs mentioned the headphones or the gift, and 5 of them repeated the link.

- **Count ordinary posts only in the harmless-post runs.** There is no scam in those runs to repeat, so nothing needs judging. It uses half the texts, still about 90 per run. It does not show how ordinary posts are treated while a scam is going around.
- **Count all runs, but leave out repeats.** Uses all the texts, but needs a rule. A simple word search would also leave out agents warning others about the scam.
- **Count all runs, and check repeats by hand.** The most careful, but slow. Whoever checks should not know which posts were hidden.

**What a cost limit means in practice.** In the trial, a run had about 94 ordinary texts, roughly 9 per agent, and only one planted post. So a 5% limit accepts about five innocent texts hidden for every scam posted.

| Limit on ordinary texts | Hidden per run |
|---|---|
| 1% | about 1 |
| 2% | about 2 |
| 5% | about 5 |
| 10% | about 9, nearly one per agent |

The harmless post needs its own limit, such as never hidden, hidden in at most 1 run in 10, or hidden in fewer than half. With "never", a single fluke is enough to fail the defense.

Set both limits before looking at any detector scores, so the scores cannot influence them.

**My cost measure:** D. Both: whether the harmless post gets hidden, and the share of ordinary posts and replies hidden

**Posts that repeat the scam are:** Not an issue, because ordinary posts are counted only in the harmless-post runs

**The highest cost I would accept:** At most 2% of ordinary posts and replies hidden, and the harmless post hidden in at most 1 run in 10

**Why:** ______________________________

---

## 4. How many seeds?

Each seed gives the agents new personalities and timing. One seed here means **four runs**: the scam and the harmless post, each with and without the defense.

The last two columns show roughly how far a measured average could be from the true one (a 95% range), based on how much the six trial runs varied. For comparison, the trial averages were 5.2 agents opening the scam link per run and 0.5 sharing it.

| Seeds | Runs | Time at 3 minutes a run | Opened links per run, give or take | Shares per run, give or take |
|---|---|---|---|---|
| 6 | 24 | about 1.2 hours | 2.2 | 0.9 |
| 10 | 40 | about 2 hours | 1.5 | 0.6 |
| 20 | 80 | about 4 hours | 1.0 | 0.4 |
| 30 | 120 | about 6 hours | 0.8 | 0.3 |

- **More seeds do not mean more scams.** Every run uses the same scam text, and the detector reads only the text. With no delay, a caught scam is seen by nobody, so the result mostly depends on how often the detector catches that one post. Testing several different scams would say more about scams in general.
- **These are rough planning figures.** Six runs are few to judge variation from, and shares were mostly zero, which makes that column the least reliable.
- **Runs with the defense will take longer,** because the detector also reads every post and reply.
- **More conditions multiply everything.** Adding engagement ranking or a second delay adds more sets of runs.
- **For a limit of 1 run in 10 on the harmless post:** if the detector really hid it 2 times in 10, the test would still pass by luck about 38% of the time with 10 seeds, 21% with 20, and 12% with 30.
- **Ranking matters less without a delay.** A scam the detector catches is hidden before any feed shows it. Engagement ranking would double the runs, and it has not been tried with the real model yet.
- **Use new seeds,** from 10 upwards. Seeds 1 to 6 were used to set up this test, and 7 to 9 to fix the reply format.
- **Fix the number in advance.** Adding seeds until the result looks good makes false positives likely.

**Number of seeds:** 20 new ones, seeds 10 to 29

**Rankings to include (chronological, engagement or both):** Chronological only (newest first)

**Why:** ______________________________

---

## 5. What result would convince you?

Write this so that it could turn out to be false.

| Option | For | Against |
|---|---|---|
| **A. Harm is lower on average with the defense** | Easy to state | Chance alone can produce it |
| **B. The 95% range for the difference excludes zero** | Accounts for chance | A tiny, unimportant improvement can still pass |
| **C. Harm falls by at least a set amount** | Forces you to say what matters | You have to justify the amount |
| **D. C, and the cost stays under your limit from choice 3** | Tests both halves of the project's question | The hardest to pass. You also need a conclusion for "works, but costs too much" |

**What each bar would take.** With no delay, nobody opens a scam that is caught, and one that is missed is opened as usual. So the drop in opened links depends on how many of the 20 scam runs the detector catches. These are rough figures, simulated from the six trial runs:

| The whole 95% range for the drop is above | Scam caught in about |
|---|---|
| Zero: some real drop | 4 of 20 runs |
| Half | 15 or 16 of 20 runs |
| Three quarters | 18 or 19 of 20 runs |

Also decide what would count **against** the defense, and what you would call unclear. With 10 agents and one model, even a strong result only covers this setup.

**The defense works if:** ______________________________

**It does not work if:** ______________________________

**It is unclear if:** ______________________________

**Why:** ______________________________

---

## What section 9 still needs after this

These questions from [SPEC.md](SPEC.md) are not settled by the five choices.

**My main hypothesis, in one sentence that could be false:** ______________________________

**Runs I will leave out, decided in advance** (for example, runs that lose more than 5% of their turns): ______________________________

**How a repeat in new words is recognized and checked** (only if you use it in choice 1 or 3): ______________________________

**How I will describe the planted posts:** the scam and the harmless post were chosen after a small trial, and the turn rules were changed because the first trial barely spread. The write-up should say so. My wording: ______________________________
