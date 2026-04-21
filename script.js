const ingredientForm = document.getElementById("ingredientForm");
const ingredientName = document.getElementById("ingredientName");
const ingredientExpiry = document.getElementById("ingredientExpiry");
const ingredientList = document.getElementById("ingredientList");
const alertsBox = document.getElementById("alertsBox");
const recipeBox = document.getElementById("recipeBox");
const wasteScoreText = document.getElementById("wasteScoreText");
const wasteMeta = document.getElementById("wasteMeta");
const wasteTrendChartCanvas = document.getElementById("wasteTrendChart");
const expiryPieChartCanvas = document.getElementById("expiryPieChart");

const chatWindow = document.getElementById("chatWindow");
const chatInput = document.getElementById("chatInput");
const sendChat = document.getElementById("sendChat");
const chatSource = document.getElementById("chatSource");

let wasteTrendChart;
let expiryPieChart;

async function api(url, method = "GET", body) {
  const config = { method, headers: { "Content-Type": "application/json" } };
  if (body) config.body = JSON.stringify(body);
  const res = await fetch(url, config);
  return res.json();
}

function escapeHtml(str) {
  return str.replace(/[&<>"']/g, (m) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    "\"": "&quot;",
    "'": "&#39;",
  }[m]));
}

async function loadIngredients() {
  const data = await api("/api/ingredients");
  ingredientList.innerHTML = "";
  if (!data.length) {
    ingredientList.innerHTML = `<p class="small">No ingredients added yet.</p>`;
    return;
  }

  data.forEach((item) => {
    const div = document.createElement("div");
    div.className = "item";
    div.innerHTML = `
      <div>
        <strong>${escapeHtml(item.name)}</strong>
        <span class="pill">Expires: ${item.expiry_date}</span>
      </div>
      <button data-id="${item.id}">Delete</button>
    `;
    div.querySelector("button").addEventListener("click", async () => {
      await api(`/api/ingredients/${item.id}`, "DELETE");
      await refreshAll();
    });
    ingredientList.appendChild(div);
  });
}

async function loadAlerts() {
  const alerts = await api("/api/alerts");
  alertsBox.innerHTML = "";
  if (!alerts.length) {
    alertsBox.innerHTML = `<p class="small">No urgent alerts. Great job managing food!</p>`;
    return;
  }
  alerts.forEach((text) => {
    const div = document.createElement("div");
    div.className = "alert";
    div.textContent = text;
    alertsBox.appendChild(div);
  });
}

async function loadRecipes() {
  const data = await api("/api/recommendations");
  recipeBox.innerHTML = "";
  const tfidf = data.tfidf_recommendations || [];
  const word2vec = data.word2vec_recommendations || [];
  const cluster = data.cluster_suggestions || [];
  const category = data.predicted_category || "unknown";

  if (!tfidf.length && !word2vec.length) {
    recipeBox.innerHTML = `<p class="small">Add ingredients to get recipe suggestions.</p>`;
    return;
  }

  const section = (title, rows) => `
    <div class="recipe">
      <strong>${title}</strong><br/>
      ${rows.length
        ? rows
            .map(
              (r) =>
                `<span class="small">${escapeHtml(r.recipe)} (score: ${r.score}) [${escapeHtml(
                  r.method || ""
                )}]</span>`
            )
            .join("<br/>")
        : `<span class="small">No suggestions yet.</span>`}
    </div>
  `;

  recipeBox.innerHTML = `
    ${section("Recommended Recipes (TF-IDF)", tfidf)}
    ${section("Smart Recommendations (Word2Vec)", word2vec)}
    <div class="recipe">
      <strong>Recipe Category Prediction</strong><br/>
      <span class="small">${escapeHtml(category)}</span>
    </div>
    <div class="recipe">
      <strong>Similar Recipes (Cluster-based)</strong><br/>
      <span class="small">Cluster: ${data.cluster_id ?? "n/a"}</span><br/>
      ${
        cluster.length
          ? cluster
              .map((r) => `<span class="small">${escapeHtml(r.recipe)} (score: ${r.score})</span>`)
              .join("<br/>")
          : `<span class="small">No cluster matches yet.</span>`
      }
    </div>
  `;
}

async function loadWasteScore() {
  const score = await api("/api/waste-score");
  wasteScoreText.textContent = `${score.score}%`;
  wasteMeta.textContent = `Saved: ${score.saved_items}/${score.total_items} | At-risk: ${score.risk_items} | Expired: ${score.expired_items}`;
}

function renderWasteTrendChart(history) {
  const labels = history.map((item) => item.metric_date);
  const scores = history.map((item) => item.waste_score);
  const risks = history.map((item) => item.risk_items);
  if (wasteTrendChart) wasteTrendChart.destroy();
  wasteTrendChart = new Chart(wasteTrendChartCanvas, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Waste Score",
          data: scores,
          borderColor: "#6fb89b",
          backgroundColor: "rgba(111,184,155,0.2)",
          tension: 0.3,
        },
        {
          label: "At-risk items",
          data: risks,
          borderColor: "#f09b75",
          backgroundColor: "rgba(240,155,117,0.2)",
          tension: 0.3,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: { legend: { position: "bottom" } },
      scales: { y: { beginAtZero: true } },
    },
  });
}

function renderExpiryPieChart(dist) {
  if (expiryPieChart) expiryPieChart.destroy();
  expiryPieChart = new Chart(expiryPieChartCanvas, {
    type: "doughnut",
    data: {
      labels: ["Expired", "Today", "Soon", "Safe"],
      datasets: [
        {
          data: [dist.expired, dist.today, dist.soon, dist.safe],
          backgroundColor: ["#ff9f9f", "#ffc88e", "#ffe89b", "#a7e7c7"],
          borderWidth: 1,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: { legend: { position: "bottom" } },
    },
  });
}

async function loadDashboardCharts() {
  const data = await api("/api/dashboard");
  renderWasteTrendChart(data.history || []);
  renderExpiryPieChart(data.expiry_distribution || { expired: 0, today: 0, soon: 0, safe: 0 });
}

function pushMessage(text, cls) {
  const div = document.createElement("div");
  div.className = `msg ${cls}`;
  div.textContent = text;
  chatWindow.appendChild(div);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

async function sendChatMessage() {
  const text = chatInput.value.trim();
  if (!text) return;
  pushMessage(text, "user");
  chatInput.value = "";
  const response = await api("/chat", "POST", { message: text });
  pushMessage(response.response, "bot");
  chatSource.textContent = `Mode: ${response.source || "aiml-intent"} | Intent: ${response.intent || "fallback"}`;
}

async function refreshAll() {
  await Promise.all([loadIngredients(), loadAlerts(), loadRecipes(), loadWasteScore(), loadDashboardCharts()]);
}

ingredientForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!ingredientName.value || !ingredientExpiry.value) return;
  await api("/api/ingredients", "POST", {
    name: ingredientName.value,
    expiry_date: ingredientExpiry.value,
  });
  ingredientForm.reset();
  await refreshAll();
});

sendChat.addEventListener("click", sendChatMessage);
chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendChatMessage();
});

refreshAll();
