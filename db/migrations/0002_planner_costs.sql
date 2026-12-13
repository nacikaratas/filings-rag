-- Planner cost tuning for SSD storage, found with EXPLAIN on a 19k-chunk corpus (docs/database.md).
-- With the default random_page_cost = 4 (spinning disks) the planner priced the GIN bitmap heap scan above a
-- sequential scan of every chunk and read 19k rows to rank 1.2k (33 ms); at 1.1 it uses the GIN index (13 ms).
-- Set per database, so it applies to every new session, including Testcontainers and docker compose.
DO $$
BEGIN
    EXECUTE format('ALTER DATABASE %I SET random_page_cost = 1.1', current_database());
END $$;
