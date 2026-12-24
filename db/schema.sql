-- Run once in the Supabase SQL editor (docs/api.md, Part 2).
create table if not exists documents (
  owner_id   uuid not null references auth.users(id) on delete cascade,
  filename   text not null,
  status     text not null check (status in ('indexing', 'ready', 'failed')),
  chunks     int  not null default 0,
  updated_at timestamptz not null default now(),
  primary key (owner_id, filename)
);

create table if not exists usage_events (
  id         bigint generated always as identity primary key,
  user_id    uuid references auth.users(id) on delete set null,
  route      text not null,
  status     int  not null,
  latency_ms int  not null,
  created_at timestamptz not null default now()
);

create table if not exists daily_usage (
  user_id   uuid not null references auth.users(id) on delete cascade,
  day       date not null,
  questions int  not null,
  primary key (user_id, day)
);

alter table daily_usage  enable row level security;
alter table documents    enable row level security;
alter table usage_events enable row level security;
