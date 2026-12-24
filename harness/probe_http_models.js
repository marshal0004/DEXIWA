// Final probe: does the backend honor `model` at the HTTP level?
// Uses the same endpoint/headers the SDK uses (config from /etc/.z-ai-config),
// never printing the key. Tests: no model, "glm-4-flash", "glm-5", "glm-4-plus".
const fs = require('fs'), https = require('https');
const cfg = JSON.parse(fs.readFileSync('/etc/.z-ai-config', 'utf-8'));

function ask(body) {
  return new Promise((resolve) => {
    const url = new URL(cfg.baseUrl + '/chat/completions');
    const payload = JSON.stringify({ thinking: { type: 'disabled' }, ...body });
    const req = https.request(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': 'Bearer ' + cfg.apiKey,
        'X-Z-AI-From': 'Z',
        ...(cfg.chatId ? { 'X-Chat-Id': cfg.chatId } : {}),
        ...(cfg.userId ? { 'X-User-Id': cfg.userId } : {}),
        ...(cfg.token ? { 'X-Token': cfg.token } : {}),
      },
    }, (res) => {
      let data = '';
      res.on('data', (c) => (data += c));
      res.on('end', () => {
        try {
          const d = JSON.parse(data);
          const got = d.model || '(none)';
          const content = d.choices ? d.choices[0].message.content : d.error || data.slice(0, 120);
          resolve(`status=${res.statusCode} echoed="${got}" content=${JSON.stringify(String(content).slice(0, 30))}`);
        } catch (e) { resolve(`status=${res.statusCode} non-JSON: ${data.slice(0, 100)}`); }
      });
    });
    req.on('error', (e) => resolve('ERROR ' + e.message));
    req.write(payload);
    req.end();
  });
}

(async () => {
  const msgs = [{ role: 'user', content: 'Reply with only: OK' }];
  console.log('no model    :', await ask({ messages: msgs }));
  console.log('glm-4-flash :', await ask({ model: 'glm-4-flash', messages: msgs }));
  console.log('glm-5       :', await ask({ model: 'glm-5', messages: msgs }));
  console.log('glm-4-plus  :', await ask({ model: 'glm-4-plus', messages: msgs }));
})();
