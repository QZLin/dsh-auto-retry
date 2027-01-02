import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, readdirSync, rmdirSync, unlinkSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { mock, test } from 'node:test'
import { apply, inject, recoverResourceStream, isResourceConflict } from '../lib/index.js'

test('client boot graph declares providers required for activation on dsh 0.4', () => {
  const manifest = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'))
  const providers = manifest.dsh.client.inject
  for (const provider of [
    '@deepseek-ai/dsh-client-ui-slots',
    '@deepseek-ai/dsh-client-ui-primitives',
    '@deepseek-ai/dsh-client-locale',
    '@deepseek-ai/dsh-client-ui-settings',
  ]) assert.ok(providers.includes(provider), `missing client provider: ${provider}`)
  const source = readFileSync(new URL('../src/client/index.tsx', import.meta.url), 'utf8')
  assert.match(source, /export const inject = \['slots', 'locale', 'configForms'\]/)
  assert.doesNotMatch(source, /timer=\{ctx\.timer\}/)
  assert.match(source, /for \(const handle of pendingTimers\) clearTimeout\(handle\)/)
})

test('retry notifications track outgoing models across switches, not previous replies or UI selection', async () => {
  const fixture = createFixture()
  try {
    const frames = []
    fixture.routes.find((route) => route.path === '/auto-retry/api/events').handler({}, {
      writeHead() {}, write(frame) { if (frame.startsWith('data: ')) frames.push(JSON.parse(frame.slice(6))) }, on() {}, end() {},
    })
    const emit = fixture.listeners.get('session/event')[0]
    const session = { id: 'model-switch' }
    const retry = (provider, policyKey = 'auto-retry') => emit(session, { type: 'llm/retry', data: { provider, policyKey, turn: 1, retry: 1, maxRetries: 2 } })
    emit(session, { type: 'assistant/message', data: { message: { source: { provider: 'old', model: 'A' } } } })
    retry('new')
    assert.equal(frames.at(-1).model, undefined)
    emit(session, { type: 'request/context', data: { provider: 'new', model: 'B' } })
    retry('new', 'built-in-policy')
    assert.equal(frames.at(-1).model, 'B')
    // A UI selection change does not describe the already dispatched request.
    emit(session, { type: 'model/selection', data: { provider: 'new', model: 'C' } })
    retry('new')
    assert.equal(frames.at(-1).model, 'B')
    const options = { sessionId: session.id, provider: 'new', model: 'C' }
    for (const middleware of fixture.listeners.get('llm/stream')) middleware(options, () => (async function* () {})())
    retry('new')
    assert.equal(frames.at(-1).model, 'C')
    assert.equal(frames[1].model, 'B') // Previously published notifications remain snapshots.
    retry('different')
    assert.equal(frames.at(-1).model, undefined)
    const loaded = { id: 'loaded', requestContext: () => ({ provider: 'p', model: 'actual' }) }
    emit(loaded, { type: 'llm/retry', data: { provider: 'p', policyKey: 'auto-retry' } })
    assert.equal(frames.at(-1).model, 'actual')
  } finally { await fixture.dispose() }
})

test('resource recovery: 400 and in-band 200 conflicts use detached progressive copies, capped at two', async () => {
  for (const status of [400, 200]) {
    const options = { messages: [{ id: 'stable', role: 'assistant', source: { replayState: { signature: 'old' } }, content: [{ type: 'reasoning', text: 'thought' }, { type: 'tool-call', id: 'call' }, { type: 'text', text: 'answer' }] }] }
    const original = structuredClone(options)
    const fail = { type: 'finish', reason: { kind: 'error', failure: { status, code: 'HTTP_4XX', message: '该话题由另一个上游资源创建' } } }
    const copies = []
    const output = []
    const stream = async function* () { yield fail }
    for await (const chunk of recoverResourceStream(options, stream, (copy) => { copies.push(copy); return stream() })) output.push(chunk)
    assert.equal(copies.length, 2)
    assert.equal(copies[0].messages[0].source.replayState, undefined)
    assert.equal(copies[0].messages[0].content.length, 3)
    assert.equal(copies[1].messages[0].content.length, 2)
    assert.equal(copies[1].messages[0].content[0].id, 'call')
    assert.deepEqual(options, original)
    assert.equal(output.length, 1)
    assert.equal(output[0].reason.failure.code, 'UPSTREAM_RESOURCE_CONFLICT')
  }
})

test('resource recovery: output, abort and unrelated failure prohibit replay', async () => {
  for (const prefix of [[], [{ type: 'text-delta', text: 'partial' }], [{ type: 'reasoning-delta', text: 'partial' }], [{ type: 'block-start' }]]) {
    const signal = AbortSignal.abort()
    const fail = { type: 'finish', reason: { kind: 'error', failure: { message: '该话题由另一个上游资源创建' } } }
    const initial = async function* () { yield* prefix; yield fail }
    let calls = 0
    for await (const _ of recoverResourceStream({ signal, messages: [] }, initial, () => { calls++; return initial() })) {}
    assert.equal(calls, 0)
    if (prefix.length) {
      for await (const _ of recoverResourceStream({ messages: [] }, initial, () => { calls++; return initial() })) {}
      assert.equal(calls, 0)
    }
  }
  assert.equal(isResourceConflict({ message: 'invalid argument', status: 400 }), false)
  assert.equal(isResourceConflict({ message: 'stream closed', status: 200 }), false)
})

test('resource recovery: successful first replay emits only the replacement response', async () => {
  const initial = async function* () { yield { type: 'finish', reason: { kind: 'error', failure: { message: 'Conversation was created by another upstream resource' } } } }
  const success = [{ type: 'text-delta', text: 'ok' }, { type: 'finish', reason: { kind: 'stop' } }]
  let calls = 0
  const output = []
  for await (const chunk of recoverResourceStream({ messages: [] }, initial, () => { calls++; return (async function* () { yield* success })() })) output.push(chunk)
  assert.equal(calls, 1)
  assert.deepEqual(output, success)
})

test('resource recovery middleware defaults off and recursive service calls share one budget', async () => {
  for (const enabled of [false, true]) {
    const fixture = createFixture(enabled ? { resourceRecovery: true } : {})
    try {
      const middleware = fixture.listeners.get('llm/stream')[0]
      let calls = 0
      const adapter = async function* () {
        calls++
        yield { type: 'finish', reason: { kind: 'error', failure: { message: '该话题由另一个上游资源创建' } } }
      }
      const llm = { stream: (options) => middleware(options, adapter) }
      // Emulate Cordis service access: an undeclared injected service throws, even in a guard.
      Object.defineProperty(fixture.ctx, 'llm', {
        get() {
          if (!inject.includes('llm')) throw new Error('cannot get property "llm" without inject')
          return llm
        },
      })
      for await (const _ of fixture.ctx.llm.stream({ messages: [] })) {}
      assert.equal(calls, enabled ? 3 : 1)
    } finally { await fixture.dispose() }
  }
})

const DEFAULT_CONFIG = {
  enabled: true,
  notify: true,
  rules: [
    { code: 'RATE_LIMIT', enabled: true, maxRetries: 2 },
    { code: 'SERVER', enabled: true, maxRetries: 2 },
    { code: 'TIMEOUT', enabled: true, maxRetries: 2 },
    { code: 'EMPTY_RESPONSE', enabled: true, maxRetries: 1 },
    { code: 'TRANSPORT', enabled: true, maxRetries: 3 },
    { code: 'UNKNOWN', enabled: true, maxRetries: 2 },
    { code: 'HTTP_4XX', enabled: false, maxRetries: 1 },
    { code: 'ABORTED', enabled: false, maxRetries: 1 },
  ],
  mainAgent: {
    requestRetry: true,
    autoContinue: true,
    continueDelayMs: 5_000,
    maxConsecutive: 5,
    continueMessage: '继续',
    idleWatchdog: false,
    idleTimeoutMs: 180_000,
    continueOnMaxTokens: false,
  },
  subAgent: { requestRetry: true },
  backoff: {
    intervalMode: 'fixed',
    initialDelayMs: 1_000,
    maxDelayMs: 30_000,
    fixedDelayMs: 100,
  },
}

/** Create an isolated host context and temporary statistics directory. */
function createFixture(overrides = {}) {
  const previousHome = process.env.DSH_HOME
  const statsHome = mkdtempSync(join(tmpdir(), 'dsh-auto-retry-test-'))
  process.env.DSH_HOME = statsHome
  const listeners = new Map()
  const disposers = []
  const eventStore = new Map()
  const warnings = []
  const routes = []
  const liveAgents = new Map((overrides.runningAgents ?? []).map((agent) => [agent.id, agent]))
  const config = {
    ...DEFAULT_CONFIG,
    ...overrides,
    mainAgent: { ...DEFAULT_CONFIG.mainAgent, ...overrides.mainAgent },
    backoff: { ...DEFAULT_CONFIG.backoff, ...overrides.backoff },
    rules: overrides.rules ?? DEFAULT_CONFIG.rules.map((rule) => ({ ...rule })),
  }
  const ctx = {
    get goals() { throw new Error('cannot get property "goals" without inject') },
    agents: {
      get: (id) => liveAgents.get(id),
      list: () => [...liveAgents.values()],
    },
    sessionProjections: {
      stateOf() { return eventStore },
      register() {
        return () => {}
      },
    },
    logger: () => ({ info() {}, warn(...args) { warnings.push(args) } }),
    on(name, listener) {
      const handlers = listeners.get(name) ?? []
      handlers.push(listener)
      listeners.set(name, handlers)
      return () => {}
    },
    effect(setup) {
      const cleanup = setup()
      if (typeof cleanup === 'function') disposers.push(cleanup)
      return () => {}
    },
    inject(services, callback) {
      if (services.includes('goals')) {
        if (overrides.goals) callback({ goals: overrides.goals, effect: ctx.effect })
        return
      }
      callback({
        webServer: {
          register(route) {
            routes.push(route)
            return () => {}
          },
        },
      })
    },
  }
  apply(ctx, config)

  return {
    ctx,
    config,
    listeners,
    warnings,
    eventStore,
    liveAgents,
    routes,
    async dispose({ keepStats = false } = {}) {
      for (const disposer of disposers.reverse()) await disposer()
      if (previousHome === undefined) delete process.env.DSH_HOME
      else process.env.DSH_HOME = previousHome
      if (!keepStats) {
        for (const name of readdirSync(statsHome)) unlinkSync(join(statsHome, name))
        rmdirSync(statsHome)
      }
    },
    cleanupStats() {
      for (const name of readdirSync(statsHome)) unlinkSync(join(statsHome, name))
      rmdirSync(statsHome)
    },
    statsPath: join(statsHome, 'auto-retry-stats.json'),
  }
}

/** Run a case with deterministic timers and always disable the fake clock. */
async function withFakeTimers(operation) {
  mock.timers.enable({ apis: ['setTimeout'] })
  try {
    await operation()
  } finally {
    mock.timers.reset()
  }
}

function createAgent(id, header = {}, eventStore = new Map()) {
  const events = []
  return {
    id,
    status: 'idle',
    session: {
      id,
      header,
      append(type, data) {
        if (type === 'llm/retry') {
          const retryKey = JSON.stringify([data.provider, data.policyKey])
          const current = eventStore.get(retryKey)
          if (current?.retry !== data.retry || current?.retryId !== data.retryId) {
            eventStore.set(retryKey, { retry: data.retry, retryId: data.retryId })
          }
        }
        events.push({ type, data })
      },
    },
    events,
    followups: [],
    cancellations: [],
    followup(message) { this.followups.push(message) },
    cancel(cause, options) { this.cancellations.push({ cause, options }) },
  }
}

test('HTTP_4XX retry budget is shared across matching status codes', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const fixture = createFixture({
      rules: [{ code: 'HTTP_4XX', enabled: true, maxRetries: 1 }],
    })
    try {
      const agent = createAgent('http-budget', {}, fixture.eventStore)
      const signal = new AbortController().signal
      let delegated = 0
      const handler = fixture.listeners.get('agent/request-error')[0]
      const sendFailure = async (code) => handler({
        agent,
        turn: 1,
        step: 1,
        provider: 'mock',
        failure: { code, message: code },
        signal,
      }, async () => { delegated += 1 })

      const first = sendFailure('HTTP_404')
      await Promise.resolve()
      mock.timers.tick(200)
      const firstResult = await first
      assert.deepEqual(fixture.warnings, [])
      assert.deepEqual(firstResult, { kind: 'retry' })
      assert.equal(await sendFailure('HTTP_409'), undefined)
      assert.equal(delegated, 1)
      assert.equal(agent.events.filter((event) => event.type === 'llm/retry').length, 1)
    } finally {
      await fixture.dispose()
    }
  })
})

/**
 * 按 dsh 会话加载器（@deepseek-ai/dsh-llm-retry invariant）的规则校验事件流：
 * 1. 同一条策略链（turn+step+provider+policyKey）内 retryId 恒定；
 * 2. 链内 retry 从 1 连续递增且不超过 maxRetries；
 * 3. retryId 不得跨链重复；
 * 4. llm/retry-started 与已排程 (retryId, retry) 一一配对。
 * 回归 v0.3.0 缺陷：预算计数被误用作链内序号，重启后会话历史整体无法加载。
 */
function assertRetryChainInvariants(agent) {
  const retries = agent.events.filter((event) => event.type === 'llm/retry')
  const chainLast = new Map()
  const chainOwner = new Map()
  for (const event of retries) {
    const { retryId, turn, step, provider, policyKey, retry, maxRetries } = event.data
    const chain = `${turn}:${step}:${provider}:${policyKey}`
    const last = chainLast.get(chain)
    if (last === undefined) {
      assert.equal(retry, 1, `chain ${chain} must start its attempt sequence at 1`)
      assert.equal(chainOwner.has(retryId), false, `retryId ${retryId} is owned by another chain`)
      chainOwner.set(retryId, chain)
    } else {
      assert.equal(retryId, last.retryId, `chain ${chain} must keep one retryId`)
      assert.equal(retry, last.retry + 1, `chain ${chain} must count attempts consecutively`)
    }
    assert.ok(retry <= maxRetries, `retry ${retry} must not exceed maxRetries ${maxRetries}`)
    chainLast.set(chain, { retryId, retry })
  }
  const scheduled = new Set(retries.map((event) => `${event.data.retryId}#${event.data.retry}`))
  const startedSeen = new Set()
  for (const event of agent.events.filter((item) => item.type === 'llm/retry-started')) {
    const key = `${event.data.retryId}#${event.data.retry}`
    assert.ok(scheduled.has(key), `retry-started ${key} pairs no scheduled attempt`)
    assert.equal(startedSeen.has(key), false, `retry-started repeats ${key}`)
    startedSeen.add(key)
  }
}

/** Build a request-error invocation against one agent with fixed turn/step/provider. */
function sendSupplementalFailure(fixture, agent, { turn, step, provider = 'mock', code, message }, signal) {
  const handler = fixture.listeners.get('agent/request-error')[0]
  return handler({ agent, turn, step, provider, failure: { code, message }, signal }, async () => undefined)
}

test('supplemental retries keep one retryId and consecutive attempts per policy chain', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const fixture = createFixture({
      rules: [{ code: 'SERVER', enabled: true, maxRetries: 2 }],
    })
    try {
      const agent = createAgent('session-abcdef12-chain', {}, fixture.eventStore)
      const signal = new AbortController().signal

      const first = sendSupplementalFailure(fixture, agent, { turn: 7, step: 84, code: 'SERVER', message: '502' }, signal)
      await Promise.resolve()
      mock.timers.tick(200)
      assert.deepEqual(await first, { kind: 'retry' })
      const second = sendSupplementalFailure(fixture, agent, { turn: 7, step: 84, code: 'SERVER', message: '502' }, signal)
      await Promise.resolve()
      mock.timers.tick(200)
      assert.deepEqual(await second, { kind: 'retry' })

      const retries = agent.events.filter((event) => event.type === 'llm/retry')
      assert.equal(retries.length, 2)
      assert.equal(retries[0].data.retryId, retries[1].data.retryId)
      assert.deepEqual(retries.map((event) => event.data.retry), [1, 2])
      assertRetryChainInvariants(agent)
    } finally {
      await fixture.dispose()
    }
  })
})

test('retry attempts restart at 1 for each new step despite a shared budget', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const fixture = createFixture({
      rules: [{ code: 'SERVER', enabled: true, maxRetries: 2 }],
    })
    try {
      const agent = createAgent('session-abcdef12-step', {}, fixture.eventStore)
      const signal = new AbortController().signal

      const firstStep = sendSupplementalFailure(fixture, agent, { turn: 1, step: 1, code: 'SERVER', message: '502' }, signal)
      await Promise.resolve()
      mock.timers.tick(200)
      assert.deepEqual(await firstStep, { kind: 'retry' })

      // 同回合的新 step 首次重试：预算跨 step 共享（已用 1/2），但链内序号必须从 1 开始——
      // v0.3.0 在此处写出 retry=2，链首跳号导致整份会话无法加载
      const secondStep = sendSupplementalFailure(fixture, agent, { turn: 1, step: 2, code: 'SERVER', message: '502' }, signal)
      await Promise.resolve()
      mock.timers.tick(200)
      assert.deepEqual(await secondStep, { kind: 'retry' })

      const retries = agent.events.filter((event) => event.type === 'llm/retry')
      assert.equal(retries.length, 2)
      assert.deepEqual(retries.map((event) => event.data.retry), [1, 1])
      assert.notEqual(retries[0].data.retryId, retries[1].data.retryId)
      assertRetryChainInvariants(agent)
    } finally {
      await fixture.dispose()
    }
  })
})

test('policy chain capacity stops retries when failure codes rotate within one step', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const fixture = createFixture({
      rules: [
        { code: 'SERVER', enabled: true, maxRetries: 1 },
        { code: 'TIMEOUT', enabled: true, maxRetries: 1 },
      ],
    })
    try {
      const agent = createAgent('session-abcdef12-rotate', {}, fixture.eventStore)
      const signal = new AbortController().signal

      const serverFailure = sendSupplementalFailure(fixture, agent, { turn: 1, step: 1, code: 'SERVER', message: '502' }, signal)
      await Promise.resolve()
      mock.timers.tick(200)
      assert.deepEqual(await serverFailure, { kind: 'retry' })

      // 重发后错误码轮换（502 重试后超时）：TIMEOUT 预算未尽，但链内序号将到 2，
      // 超过 maxRetries=1 会被加载器拒绝——链容量闸门必须放行终局而不是写超额事件
      const timeoutFailure = sendSupplementalFailure(fixture, agent, { turn: 1, step: 1, code: 'TIMEOUT', message: 'timed out' }, signal)
      await Promise.resolve()
      mock.timers.tick(200)
      assert.equal(await timeoutFailure, undefined)

      const retries = agent.events.filter((event) => event.type === 'llm/retry')
      assert.equal(retries.length, 1)
      assert.equal(retries[0].data.retry, 1)
      assertRetryChainInvariants(agent)
    } finally {
      await fixture.dispose()
    }
  })
})

test('a cancelled supplemental retry keeps its chain attempt for the next retry', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const fixture = createFixture({
      rules: [{ code: 'SERVER', enabled: true, maxRetries: 2 }],
    })
    try {
      const agent = createAgent('session-abcdef12-cancel', {}, fixture.eventStore)
      const controller = new AbortController()

      const cancelled = sendSupplementalFailure(fixture, agent, { turn: 1, step: 1, code: 'SERVER', message: '502' }, controller.signal)
      await Promise.resolve()
      controller.abort()
      assert.equal(await cancelled, undefined)

      // 排程事件已入会话历史，链内序号已消耗且必须保持连续——下一次重试接着写 retry=2
      const retried = sendSupplementalFailure(fixture, agent, { turn: 1, step: 1, code: 'SERVER', message: '502' }, new AbortController().signal)
      await Promise.resolve()
      mock.timers.tick(200)
      assert.deepEqual(await retried, { kind: 'retry' })

      const retries = agent.events.filter((event) => event.type === 'llm/retry')
      assert.deepEqual(retries.map((event) => event.data.retry), [1, 2])
      assert.equal(retries[0].data.retryId, retries[1].data.retryId)
      assertRetryChainInvariants(agent)
    } finally {
      await fixture.dispose()
    }
  })
})

test('new user input cancels a pending automatic continuation', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const fixture = createFixture({ mainAgent: { continueDelayMs: 100 } })
    try {
      const agent = createAgent('manual-intervention')
      fixture.liveAgents.set(agent.id, agent)
      const onSessionEvent = fixture.listeners.get('session/event')[0]
      onSessionEvent(agent.session, {
        type: 'turn/end',
        data: { turn: 1, reason: { kind: 'error', error: { code: 'UNKNOWN' } } },
      })
      fixture.listeners.get('agent/inbox/inserted')[0]({
        agent,
        message: { id: 'user-1', role: 'user', source: { kind: 'user' } },
      })
      mock.timers.tick(1_000)
      assert.equal(agent.followups.length, 0)
    } finally {
      await fixture.dispose()
    }
  })
})

test('watchdog hot updates arm and replace the running agent timer', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const fixture = createFixture({ mainAgent: { idleTimeoutMs: 100 } })
    try {
      const agent = createAgent('watchdog-hot-update')
      agent.status = 'running'
      fixture.liveAgents.set(agent.id, agent)
      fixture.listeners.get('agent/status')[0]({ agent, status: 'running' })
      fixture.config.mainAgent.idleWatchdog = true
      fixture.listeners.get('loader/volatile-update')[0]()
      mock.timers.tick(99)
      assert.equal(agent.cancellations.length, 0)

      fixture.config.mainAgent.idleTimeoutMs = 50
      fixture.listeners.get('loader/volatile-update')[0]()
      mock.timers.tick(49)
      assert.equal(agent.cancellations.length, 0)
      mock.timers.tick(1)
      assert.equal(agent.cancellations.length, 1)
      assert.equal(agent.cancellations[0].cause.kind, 'hook')
    } finally {
      await fixture.dispose()
    }
  })
})

test('plugin mount arms a watchdog for an already-running main agent', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const agent = createAgent('already-running')
    agent.status = 'running'
    const fixture = createFixture({
      mainAgent: { idleWatchdog: true, idleTimeoutMs: 100 },
      runningAgents: [agent],
    })
    try {
      fixture.liveAgents.set(agent.id, agent)
      mock.timers.tick(100)
      assert.equal(agent.cancellations.length, 1)
      assert.equal(agent.cancellations[0].cause.kind, 'hook')
    } finally {
      await fixture.dispose()
    }
  })
})

test('unloading the plugin cancels an in-flight supplemental retry wait', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const fixture = createFixture()
    const agent = createAgent('dispose-during-retry')
    const handler = fixture.listeners.get('agent/request-error')[0]
    const pending = handler({
      agent,
      turn: 1,
      step: 1,
      provider: 'mock',
      failure: { code: 'RATE_LIMIT', message: 'rate limited' },
      signal: new AbortController().signal,
    }, async () => undefined)

    await fixture.dispose()
    assert.equal(await pending, undefined)
    assert.equal(agent.events.some((event) => event.type === 'llm/retry-started'), false)
  })
})

test('dashboard counts only error turns as failures', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const fixture = createFixture()
    try {
      const agent = createAgent('stats-outcomes')
      const onSessionEvent = fixture.listeners.get('session/event')[0]
      for (const [turn, kind] of [[1, 'aborted'], [2, 'max-tokens'], [3, 'blocked'], [4, 'error']]) {
        onSessionEvent(agent.session, { type: 'turn/end', data: { turn, reason: { kind } } })
      }

      const statsRoute = fixture.routes.find((route) => route.path === '/auto-retry')
      let report
      await statsRoute.handler({ url: '/auto-retry/api/stats?days=0' }, {
        writeHead() {},
        end(body) { report = JSON.parse(body) },
      })
      assert.equal(report.summary.failedTurns, 1)
      assert.equal(report.byDay.reduce((sum, day) => sum + day.failedTurns, 0), 1)
      assert.equal(report.events.filter((event) => event.kind === 'turn-end').length, 4)
      fixture.listeners.get('session/event')[0](agent.session, {
        type: 'turn/end',
        data: { turn: 5, reason: { kind: 'completed' } },
      })
      let successfulReport
      await statsRoute.handler({ url: '/auto-retry/api/stats?days=0' }, {
        writeHead() {},
        end(body) { successfulReport = JSON.parse(body) },
      })
      assert.equal(successfulReport.summary.successTurnsWithRetries, 0)
    } finally {
      await fixture.dispose()
    }
  })
})

test('statistics snapshot is atomically flushed during plugin disposal', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const fixture = createFixture()
    const agent = createAgent('flush-stats')
    fixture.listeners.get('session/event')[0](agent.session, {
      type: 'turn/end',
      data: { turn: 1, reason: { kind: 'error', error: { code: 'UNKNOWN' } } },
    })
    await fixture.dispose({ keepStats: true })
    const document = JSON.parse(readFileSync(fixture.statsPath, 'utf8'))
    assert.equal(document.version, 1)
    assert.equal(document.events[0].outcome, 'error')
    fixture.cleanupStats()
  })
})

test('plugin source includes a stale-write revision fence', () => {
  const source = readFileSync(new URL('../src/client/index.tsx', import.meta.url), 'utf8')
  assert.match(source, /\], baselineRevision\)/)
  assert.match(source, /notify: typeof source\.notify === 'boolean'/)
  assert.match(source, /const events = Array\.isArray\(stats\?\.events\)[\s\S]*?const empty = stats !== null/)
})

test('host retry buckets do not duplicate or parse serialized keys', () => {
  const source = readFileSync(new URL('../src/index.ts', import.meta.url), 'utf8')
  assert.doesNotMatch(source, /function retryBucketKey\(/)
  assert.equal((source.match(/function clearRetryBucketsOfSession\(/g) ?? []).length, 1)
  assert.match(source, /const retryBuckets = new Map<string, Map<number, Map<string, number>>>/)
  assert.doesNotMatch(source, /JSON\.parse\(key\)/)
})

test('client request generations prevent stale dashboard results and defer first fetch', () => {
  const source = readFileSync(new URL('../src/client/index.tsx', import.meta.url), 'utf8')
  assert.match(source, /generation === requestGeneration\.current/)
  assert.match(source, /requestGeneration\.current \+= 1/)
  assert.match(source, /loaded && expanded && requestedRange === range/)
  assert.match(source, /setRequestedRange\(range\)/)
})

test('retry budgets use nested maps rather than serialized key parsing', () => {
  const source = readFileSync(new URL('../src/index.ts', import.meta.url), 'utf8')
  assert.match(source, /new Map<string, Map<number, Map<string, number>>>/)
  assert.doesNotMatch(source, /JSON\.parse\(key\)/)
})

test('client bundle imports the React portal from the React DOM seed', () => {
  const bundle = readFileSync(new URL('../lib/client.js', import.meta.url), 'utf8')
  assert.match(bundle, /require\("react-dom"\)/)
  assert.doesNotMatch(bundle, /require\("react-dom\/client"\).*createPortal/)
})

test('always retry policy does not display a bounded retry-code list', () => {
  const source = readFileSync(new URL('../src/client/index.tsx', import.meta.url), 'utf8')
  assert.match(source, /policy\?\.mode === 'always'\s*\? \[t\('builtInAnyFailure'\)\]/)
})

test('non-transient turn failures skip automatic continuation', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const fixture = createFixture({ mainAgent: { continueDelayMs: 100 } })
    try {
      const agent = createAgent('tool-activation-failure')
      fixture.liveAgents.set(agent.id, agent)
      fixture.listeners.get('session/event')[0](agent.session, {
        type: 'turn/end',
        data: { turn: 1, reason: { kind: 'error', error: { code: 'TOOL_ACTIVATION_FAILED' } } },
      })
      mock.timers.tick(1_000)
      assert.equal(agent.followups.length, 0)
    } finally {
      await fixture.dispose()
    }
  })
})

test('a throwing cancel during watchdog recovery does not escape the timer', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const agent = createAgent('watchdog-cancel-throws')
    agent.status = 'running'
    agent.cancel = () => { throw new Error('queue write failed') }
    const fixture = createFixture({
      mainAgent: { idleWatchdog: true, idleTimeoutMs: 100 },
      runningAgents: [agent],
    })
    try {
      fixture.liveAgents.set(agent.id, agent)
      assert.doesNotThrow(() => mock.timers.tick(100))
      assert.equal(fixture.warnings.length, 2)
      assert.match(String(fixture.warnings[1][0]), /看门狗取消请求失败/)
    } finally {
      await fixture.dispose()
    }
  })
})

test('legacy rule lists gain the newer failure codes from the shipped defaults', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const fixture = createFixture({
      rules: [{ code: 'RATE_LIMIT', enabled: true, maxRetries: 1 }],
    })
    try {
      const agent = createAgent('legacy-rules')
      const handler = fixture.listeners.get('agent/request-error')[0]
      const pending = handler({
        agent,
        turn: 1,
        step: 1,
        provider: 'mock',
        failure: { code: 'STREAM_CLOSED', message: 'stream closed' },
        signal: new AbortController().signal,
      }, async () => undefined)
      mock.timers.tick(1_000)
      assert.deepEqual(await pending, { kind: 'retry' })
      assert.equal(agent.events[0].type, 'llm/retry')
      assert.equal(agent.events[0].data.failure.code, 'STREAM_CLOSED')
    } finally {
      await fixture.dispose()
    }
  })
})

test('an explicitly empty rule list disables supplemental retries', { concurrency: false }, async () => {
  await withFakeTimers(async () => {
    const fixture = createFixture({ rules: [] })
    try {
      const agent = createAgent('empty-rules')
      const handler = fixture.listeners.get('agent/request-error')[0]
      const result = await handler({
        agent,
        turn: 1,
        step: 1,
        provider: 'mock',
        failure: { code: 'STREAM_CLOSED', message: 'stream closed' },
        signal: new AbortController().signal,
      }, async () => undefined)
      assert.equal(result, undefined)
      assert.equal(agent.events.length, 0)
    } finally {
      await fixture.dispose()
    }
  })
})

for (const scenario of ['disarmed', 'paused', 'off', 'changed', 'already-paused', 'throws', 'manual-pause']) {
  test('Goal retry recovery: ' + scenario, { concurrency: false }, async () => {
    await withFakeTimers(async () => {
      let goal = { id: 'goal-test', revision: 1, phase: 'active', activation: 'armed' }
      const resumed = []
      const fixture = createFixture({
        mainAgent: { continueDelayMs: 100, resumeGoalOnRetry: scenario !== 'off' },
        goals: {
          get: () => ({ ...goal }),
          resume(agent, ref) {
            resumed.push(ref)
            assert.equal(agent.followups.length, 0)
            if (scenario === 'throws') throw new Error('budget exhausted')
            goal = { ...goal, phase: 'active', activation: 'armed' }
          },
        },
      })
      try {
        const agent = createAgent('goal-retry-' + scenario)
        fixture.liveAgents.set(agent.id, agent)
        if (scenario === 'already-paused') goal.phase = 'paused'
        agent.status = 'running'
        for (const handler of fixture.listeners.get('agent/status')) handler({ agent, status: 'running' })
        agent.status = 'idle'
        goal = { ...goal, activation: 'disarmed' }
        if (scenario === 'paused') goal = { ...goal, phase: 'paused', revision: 2 }
        fixture.listeners.get('session/event')[0](agent.session, {
          type: 'turn/end', data: { turn: 1, reason: { kind: 'error', error: { code: 'SERVER' } } },
        })
        if (scenario === 'changed') goal = { ...goal, revision: 3 }
        if (scenario === 'manual-pause') {
          goal = { ...goal, phase: 'paused', revision: 2 }
          for (const handler of fixture.listeners.get('goal/changed')) handler({ agent, change: { operation: 'pause' } })
        }
        mock.timers.tick(100)
        assert.equal(resumed.length, ['disarmed', 'paused', 'throws'].includes(scenario) ? 1 : 0)
        assert.equal(agent.followups.length, 1)
        if (resumed.length) assert.deepEqual(resumed[0], { id: goal.id, revision: scenario === 'paused' ? 2 : 1 })
      } finally {
        await fixture.dispose()
      }
    })
  })
}
