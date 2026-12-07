import crypto from 'node:crypto';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const HARNESS_REPO = path.resolve(
  process.env.WARGAMING_REPO || path.resolve(HERE, '../../Wargaming'),
);

async function main() {
  const { createClient } = await import(
    pathToFileURL(path.join(HARNESS_REPO, 'web/node_modules/@connectrpc/connect/dist/esm/index.js')).href
  );
  const { createGrpcWebTransport } = await import(
    pathToFileURL(path.join(HARNESS_REPO, 'web/node_modules/@connectrpc/connect-web/dist/esm/index.js')).href
  );
  const {
    AssistantService,
    WorkspaceService,
    AssistantRole,
    TaskMode,
    TaskState,
    FindingTopic,
    AssessmentUrgency,
    OrderActionKind,
    OrderStatus,
  } = await import(
    pathToFileURL(path.join(HARNESS_REPO, 'web/src/gen/wargame/v1/evidence_pb.ts')).href
  );

  const addr = process.argv[2];
  const reqJson = JSON.parse(process.argv[3]);
  const transport = createGrpcWebTransport({ baseUrl: addr });
  const assistant = createClient(AssistantService, transport);
  const workspace = createClient(WorkspaceService, transport);

  const perspective = {
    sessionId: reqJson.session_id,
    epoch: reqJson.epoch,
    observerId: reqJson.observer_id,
  };

  if (reqJson.standing_orders) {
    const cur = await workspace.getStandingOrders({ perspective });
    if (cur.text !== reqJson.standing_orders) {
      await workspace.saveStandingOrders({
        perspective,
        text: reqJson.standing_orders,
        expectedVersion: cur.version,
        idempotencyKey: `so-${crypto.randomUUID()}`,
      });
    }
  }

  const caps = await assistant.describeAssistant({});
  const roleMap: Record<string, AssistantRole> = {
    xo: AssistantRole.XO,
    g2: AssistantRole.INTELLIGENCE,
    g3: AssistantRole.OPERATIONS_AND_TRAINING,
    g4: AssistantRole.LOGISTICS,
  };
  const modeMap: Record<string, TaskMode> = {
    briefing: TaskMode.BRIEFING,
    draft_orders: TaskMode.DRAFT_ORDERS,
  };

  const t0 = Date.now();
  const initial = await assistant.submitQuestion({
    perspective,
    role: roleMap[reqJson.role || 'xo'],
    question: reqJson.question,
    revision: BigInt(reqJson.revision),
    idempotencyKey: `eval-${crypto.randomUUID()}`,
    mode: modeMap[reqJson.mode || 'briefing'],
  });

  let task = initial;
  const deadline = Date.now() + 315000;
  while (Date.now() < deadline) {
    task = await assistant.getTask({ perspective, taskId: initial.taskId });
    if (
      task.state === TaskState.SUCCEEDED ||
      task.state === TaskState.FAILED ||
      task.state === TaskState.CANCELLED
    ) {
      break;
    }
    await new Promise((r) => setTimeout(r, 400));
  }
  const wallMs = Date.now() - t0;

  const children = [];
  for (const cid of task.childTaskIds || []) {
    const c = await assistant.getTask({ perspective, taskId: cid });
    children.push({
      taskId: c.taskId,
      role: AssistantRole[c.role],
      model: c.model,
      provider: c.provider,
      thinkingEffort: c.thinkingEffort,
      state: TaskState[c.state],
      elapsedMs: Number(c.elapsedMs),
      promptTokens: Number(c.promptTokens),
      completionTokens: Number(c.completionTokens),
      error: c.error,
      assessments: (c.assessments || []).map((a) => ({
        topic: FindingTopic[a.topic],
        urgency: AssessmentUrgency[a.urgency],
        entityIds: a.entityIds,
        text: a.text,
        uncertainty: a.uncertainty,
        decisionProposal: a.decisionProposal ? {
          question: a.decisionProposal.question,
          choices: a.decisionProposal.choices,
        } : null,
      })),
    });
  }

  let fullOrders: unknown[] = [];
  if ((task.draftedOrders || []).length > 0) {
    const listed = await workspace.listOrders({ perspective, limit: 50, offset: 0 });
    const draftIds = new Set(task.draftedOrders.map((d) => d.orderId));
    fullOrders = listed.orders
      .filter((o) => draftIds.has(o.orderId))
      .map((o) => ({
        orderId: o.orderId,
        title: o.title,
        body: o.body,
        status: OrderStatus[o.status],
        actionKind: o.payload ? OrderActionKind[o.payload.actionKind] : 'UNSPECIFIED',
        targetUnitId: o.payload?.targetUnitId || '',
        targetUnitLabel: o.payload?.targetUnitLabel || '',
        targetObservationId: o.payload?.targetObservationId || '',
        hasDestination: Boolean(o.payload?.destination),
      }));
  }

  console.log(JSON.stringify({
    capabilities: { available: caps.available, status: caps.status },
    wallMs,
    task: {
      taskId: task.taskId,
      role: AssistantRole[task.role],
      mode: TaskMode[task.mode],
      model: task.model,
      provider: task.provider,
      thinkingEffort: task.thinkingEffort,
      state: TaskState[task.state],
      revision: Number(task.revision),
      includedObservations: task.includedObservations,
      omittedObservations: task.omittedObservations,
      elapsedMs: Number(task.elapsedMs),
      promptTokens: Number(task.promptTokens),
      completionTokens: Number(task.completionTokens),
      error: task.error,
      answer: task.answer,
      assessments: (task.assessments || []).map((a) => ({
        topic: FindingTopic[a.topic],
        urgency: AssessmentUrgency[a.urgency],
        entityIds: a.entityIds,
        text: a.text,
        uncertainty: a.uncertainty,
        decisionProposal: a.decisionProposal ? {
          question: a.decisionProposal.question,
          choices: a.decisionProposal.choices,
        } : null,
      })),
      draftedOrders: (task.draftedOrders || []).map((d) => ({
        orderId: d.orderId,
        title: d.title,
        actionKind: OrderActionKind[d.actionKind],
        role: AssistantRole[d.role],
        status: OrderStatus[d.status],
      })),
      fullOrders,
      children,
    },
  }));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
