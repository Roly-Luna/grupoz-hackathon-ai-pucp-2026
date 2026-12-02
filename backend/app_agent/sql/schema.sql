-- Conversation log of the agent API. The agent state itself (messages, tool calls, files)
-- lives in the LangGraph checkpoint tables created by PostgresSaver.setup().

create table if not exists public.agent_threads (
    thread_id  text        primary key,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create table if not exists public.agent_messages (
    id           bigint      generated always as identity primary key,
    thread_id    text        not null references public.agent_threads (thread_id) on delete cascade,
    created_at   timestamptz not null default now(),
    user_message text        not null,
    ai_message   text        not null,
    tool_calls   jsonb       not null default '[]'::jsonb,
    model        text        not null,
    latency_ms   real        not null
);

create index if not exists agent_messages_thread_idx on public.agent_messages (thread_id, created_at);

-- Server-side access only: no policies, so the Supabase public API cannot read these tables.
alter table public.agent_threads enable row level security;
alter table public.agent_messages enable row level security;
alter table if exists public.checkpoints enable row level security;
alter table if exists public.checkpoint_blobs enable row level security;
alter table if exists public.checkpoint_writes enable row level security;
alter table if exists public.checkpoint_migrations enable row level security;
