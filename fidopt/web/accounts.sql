-- fidopt.io's record of its accounts (worker.mjs): what a reader answered to a remark of KonfAI Scout, their last
-- answer to each; each use of the benchmark an account chose to have counted (fidopt login); and what it brought.
--   npx wrangler d1 execute fidopt --remote --file=fidopt/web/accounts.sql
CREATE TABLE IF NOT EXISTS votes (account TEXT NOT NULL, remark TEXT NOT NULL, vote TEXT NOT NULL, at TEXT NOT NULL, PRIMARY KEY (account, remark));
CREATE TABLE IF NOT EXISTS uses (account TEXT NOT NULL, command TEXT NOT NULL, dataset TEXT, cases INTEGER, at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS uses_account ON uses (account);
-- A method or a dataset brought to the benchmark, under the account that brought it: a name has one account. Its
-- status: proposed, unofficial (checked to run, shown and ranked nowhere official), accepted or rejected.
CREATE TABLE IF NOT EXISTS entries (kind TEXT NOT NULL, name TEXT NOT NULL, account TEXT NOT NULL, about TEXT NOT NULL,
                                    status TEXT NOT NULL DEFAULT 'proposed', at TEXT NOT NULL, PRIMARY KEY (kind, name));
