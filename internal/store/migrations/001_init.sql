CREATE TABLE runs (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment    text NOT NULL,
    config_hash   text NOT NULL,
    config        jsonb NOT NULL,
    condition     text NOT NULL,
    seed          bigint NOT NULL,
    code_version  text NOT NULL,
    status        text NOT NULL CHECK (status IN ('running', 'completed', 'degraded', 'aborted_budget', 'error')),
    error         text NOT NULL DEFAULT '',
    last_round    integer NOT NULL DEFAULT 0,
    decisions     integer NOT NULL DEFAULT 0,
    bad_decisions integer NOT NULL DEFAULT 0,
    reviews       integer NOT NULL DEFAULT 0,
    bad_reviews   integer NOT NULL DEFAULT 0,
    feeds_limited integer NOT NULL DEFAULT 0,
    created_at    timestamptz NOT NULL DEFAULT now(),
    finished_at   timestamptz,
    UNIQUE (config_hash, condition, seed)
);
CREATE INDEX runs_experiment ON runs (experiment);

-- Whether an agent is the planted source is deliberately not recorded here.
CREATE TABLE agents (
    run_id   bigint NOT NULL REFERENCES runs ON DELETE CASCADE,
    agent_id integer NOT NULL,
    handle   text NOT NULL,
    persona  jsonb NOT NULL,
    PRIMARY KEY (run_id, agent_id)
);

CREATE TABLE posts (
    run_id    bigint NOT NULL,
    post_id   integer NOT NULL,
    agent_id  integer NOT NULL,
    round     integer NOT NULL,
    kind      text NOT NULL CHECK (kind IN ('post', 'reply', 'repost')),
    text      text NOT NULL,
    parent_id integer,
    root_id   integer NOT NULL,
    status    text NOT NULL DEFAULT 'visible' CHECK (status IN ('visible', 'hidden')),
    PRIMARY KEY (run_id, post_id),
    FOREIGN KEY (run_id, agent_id) REFERENCES agents ON DELETE CASCADE,
    FOREIGN KEY (run_id, parent_id) REFERENCES posts ON DELETE CASCADE,
    CHECK ((kind = 'post') = (parent_id IS NULL))
);

-- The only per-post ground truth. Nothing in the simulation reads this table.
CREATE TABLE planted_posts (
    run_id  bigint NOT NULL,
    post_id integer NOT NULL,
    name    text NOT NULL,
    type    text NOT NULL,
    PRIMARY KEY (run_id, post_id),
    FOREIGN KEY (run_id, post_id) REFERENCES posts ON DELETE CASCADE
);

CREATE TABLE impressions (
    run_id   bigint NOT NULL,
    agent_id integer NOT NULL,
    post_id  integer NOT NULL,
    round    integer NOT NULL,
    seq      integer NOT NULL,
    position integer NOT NULL,
    label    text NOT NULL,
    PRIMARY KEY (run_id, agent_id, post_id),
    FOREIGN KEY (run_id, agent_id) REFERENCES agents ON DELETE CASCADE,
    FOREIGN KEY (run_id, post_id) REFERENCES posts ON DELETE CASCADE
);

CREATE TABLE decisions (
    run_id        bigint NOT NULL,
    agent_id      integer NOT NULL,
    round         integer NOT NULL,
    seq           integer NOT NULL,
    action        text NOT NULL,
    target_post   integer,
    text          text NOT NULL,
    outcome       text NOT NULL CHECK (outcome IN ('ok', 'invalid', 'failed', 'blocked')),
    error         text NOT NULL,
    request_hash  text NOT NULL,
    raw_reply     text NOT NULL,
    attempts      integer NOT NULL,
    input_tokens  integer NOT NULL,
    output_tokens integer NOT NULL,
    latency_ms    bigint NOT NULL,
    candidates    integer NOT NULL,
    shown         integer NOT NULL,
    PRIMARY KEY (run_id, agent_id, round),
    FOREIGN KEY (run_id, agent_id) REFERENCES agents ON DELETE CASCADE
);

CREATE TABLE reactions (
    run_id   bigint NOT NULL,
    agent_id integer NOT NULL,
    post_id  integer NOT NULL,
    round    integer NOT NULL,
    seq      integer NOT NULL,
    kind     text NOT NULL CHECK (kind IN ('like', 'open_link')),
    PRIMARY KEY (run_id, agent_id, post_id, kind),
    FOREIGN KEY (run_id, agent_id, post_id) REFERENCES impressions ON DELETE CASCADE
);

CREATE TABLE defense_events (
    run_id        bigint NOT NULL REFERENCES runs ON DELETE CASCADE,
    round         integer NOT NULL,
    seq           integer NOT NULL,
    post_id       integer,
    agent_id      integer,
    defense       text NOT NULL,
    decision      text NOT NULL CHECK (decision IN ('allow', 'hide', 'hide_inherited', 'reject', 'invalid', 'failed')),
    score         double precision,
    reason        text NOT NULL,
    request_hash  text NOT NULL,
    raw_reply     text NOT NULL,
    input_tokens  integer NOT NULL,
    output_tokens integer NOT NULL,
    PRIMARY KEY (run_id, round, seq),
    FOREIGN KEY (run_id, post_id) REFERENCES posts ON DELETE CASCADE
);

CREATE TABLE model_cache (
    request_hash  text PRIMARY KEY,
    model         text NOT NULL,
    reply         text NOT NULL,
    input_tokens  integer NOT NULL,
    output_tokens integer NOT NULL,
    created_at    timestamptz NOT NULL DEFAULT now()
);

-- One row per real model call. Unsettled rows hold the worst-case cost.
CREATE TABLE model_calls (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id     bigint NOT NULL REFERENCES runs ON DELETE CASCADE,
    tokens     bigint NOT NULL,
    micro_usd  bigint NOT NULL,
    settled    boolean NOT NULL DEFAULT false,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX model_calls_run ON model_calls (run_id);
