// Probe: can the SDK chat completions select specific models?
// Usage per dist/index.d.ts: const zai = await ZAI.create();
// Tests: default, "glm-4-flash" (small/decision lane), "glm-5" (big/brain lane).
// Ground truth = the `model` field echoed in each response.
const ZAI = require('/home/z/.bun/install/global/node_modules/z-ai-web-dev-sdk').default;

async function tryModel(label, body) {
  try {
    const zai = await ZAI.create();
    const res = await zai.chat.completions.create(body);
    const got = res && res.model ? res.model : '(no model field)';
    const content = res && res.choices ? res.choices[0].message.content : '';
    console.log(`${label}: echoed model="${got}" content=${JSON.stringify(String(content).slice(0, 40))}`);
  } catch (e) {
    console.log(`${label}: ERROR ${String(e && e.message ? e.message : e).slice(0, 160)}`);
  }
}

(async () => {
  const msgs = [{ role: 'user', content: 'Reply with only: OK' }];
  await tryModel('default    ', { messages: msgs });
  await tryModel('glm-4-flash', { model: 'glm-4-flash', messages: msgs });
  await tryModel('glm-5      ', { model: 'glm-5', messages: msgs });
})();
