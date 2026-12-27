-- Runs can only be replayed by the simulation version that made them.
ALTER TABLE runs ADD COLUMN sim_version integer NOT NULL DEFAULT 1;
ALTER TABLE runs ALTER COLUMN sim_version DROP DEFAULT;
