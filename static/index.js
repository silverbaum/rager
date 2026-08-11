const chat = document.getElementById("chat");
const form = document.getElementById("chat-form");
const messageInput = form.querySelector('input[name="message"]');
const historyField = document.getElementById("history-field");
const submitButton = form.querySelector('button[type="submit"]');

function scrollToBottom() {
  chat.scrollTop = chat.scrollHeight;
}

function appendUserBubble(text) {
  document.getElementById("empty-state")?.remove();
  const bubble = document.createElement("div");
  bubble.className = "message user";
  bubble.textContent = text;
  chat.append(bubble);
}

function appendErrorBubble() {
  const bubble = document.createElement("div");
  bubble.className = "message assistant error";
  bubble.textContent = "Something went wrong. Try again.";
  chat.append(bubble);
}

// Splits a growing SSE buffer into complete "event:/data:" blocks (separated
// by a blank line) plus whatever incomplete tail is still waiting on more
// bytes from the reader.
function drainSSEEvents(buffer) {
  const blocks = buffer.split("\n\n");
  const remainder = blocks.pop() ?? "";
  const events = blocks.filter(Boolean).map((block) => {
    let type = "message";
    let data = "";
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) type = line.slice(6).trim();
      else if (line.startsWith("data:")) data += line.slice(5).trim();
    }
    return { type, data };
  });
  return { events, remainder };
}

async function streamReply(message) {
  appendUserBubble(message);

  const bubble = document.createElement("div");
  bubble.className = "message assistant streaming";
  const content = document.createElement("span");
  const cursor = document.createElement("span");
  cursor.className = "cursor";
  bubble.append(content, cursor);
  chat.append(bubble);
  scrollToBottom();

  submitButton.disabled = true;
  let gotToken = false;
  let finished = false;

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({ message, history: historyField.value }),
    });
    if (!response.ok || !response.body) throw new Error(`Request failed: ${response.status}`);

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const drained = drainSSEEvents(buffer);
      buffer = drained.remainder;

      for (const { type, data } of drained.events) {
        if (!data) continue;
        const payload = JSON.parse(data);

        if (type === "token") {
          if (!gotToken) {
            gotToken = true;
            content.className = "";
            content.textContent = "";
          }
          content.textContent += payload.text;
          scrollToBottom();
        } else if (type === "status" && !gotToken) {
          content.className = "status";
          content.textContent = payload.text;
          scrollToBottom();
        } else if (type === "done") {
          finished = true;
          bubble.className = "message assistant markdown";
          bubble.innerHTML = payload.html;
          renderMathInElement(bubble, {
            delimiters: [
              { left: "\\[", right: "\\]", display: true },
              { left: "\\(", right: "\\)", display: false },
            ],
          });
          historyField.value = payload.history;
          scrollToBottom();
        } else if (type === "error") {
          throw new Error(payload.text || "Something went wrong.");
        }
      }
    }

    if (!finished) throw new Error("Stream ended unexpectedly");
  } catch (err) {
    bubble.remove();
    messageInput.value = message;
    appendErrorBubble();
    scrollToBottom();
  } finally {
    submitButton.disabled = false;
    messageInput.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = messageInput.value.trim();
  if (!text) return;
  messageInput.value = "";
  streamReply(text);
});

chat.addEventListener("click", (event) => {
  const suggestion = event.target.closest(".suggestion");
  if (!suggestion) return;
  messageInput.value = suggestion.textContent;
  form.requestSubmit();
});

// Enter submits; the input is single-line so this is just focus convenience.
messageInput.focus();
