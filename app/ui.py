# app/ui.py
"""UI templates and frontend assets."""


def make_html() -> str:
    """Generate the main HTML interface."""
    return """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>OULAD Recommender Demo</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
  <style>
    body { background: #f6f7f9; }
    .card-item { margin-bottom: 10px; }
    .badge-type { text-transform: capitalize; }
    .icon { font-size: 20px; margin-right: 6px; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace; }
    .section-title { font-size: 0.95rem; font-weight: 600; color: #333; margin: 14px 0 8px; }
  </style>
</head>
<body>
<div class="container py-4">
  <div class="d-flex align-items-center justify-content-between mb-2">
    <h3 class="mb-0">📚 OULAD Recommender Demo</h3>
    <button class="btn btn-outline-secondary btn-sm" onclick="sample()">Random sample</button>
  </div>

  <div class="text-muted mb-3">
    Enter <span class="mono">user_id</span> + <span class="mono">course_session_id</span> (vd: <span class="mono">CCC__2014B</span>).
    Model: Popularity / ALS / GRU4Rec.
  </div>

  <div class="card mb-3">
    <div class="card-body">
      <div class="row g-2">
        <div class="col-md-3">
          <input id="user_id" class="form-control" placeholder="User ID">
        </div>
        <div class="col-md-3">
          <input id="course" class="form-control" placeholder="Course (e.g. CCC__2014B)">
        </div>
        <div class="col-md-2">
          <select id="model" class="form-select">
            <option value="popularity">Popularity</option>
            <option value="als">ALS</option>
            <option value="gru4rec">GRU4Rec</option>
          </select>
        </div>
        <div class="col-md-2">
          <input id="k" class="form-control" value="10">
        </div>
        <div class="col-md-2 d-grid">
          <button class="btn btn-primary" onclick="go()">Recommend</button>
        </div>
      </div>

      <div id="info" class="small text-muted mt-2"></div>
    </div>
  </div>

  <div id="summary"></div>

  <div class="section-title">Recommended items</div>
  <div id="out"></div>
</div>

<script>
function icon(type) {
  const t = (type||"").toLowerCase();
  const m = {
    forum: "💬",
    forumng: "💬",
    quiz: "✅",
    resource: "📄",
    page: "📘",
    homepage: "🏠",
    glossary: "📚",
    oucontent: "🧩",
    subpage: "🧾",
    url: "🔗"
  };
  return m[t] || "📦";
}

function esc(s){ return (""+s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;"); }

function fmtAssess(a){
  const d = (a.date === null || a.date === undefined) ? "N/A" : ("Day " + a.date);
  const w = (a.weight === null || a.weight === undefined) ? "N/A" : (a.weight + "%");
  return `${esc(a.assessment_type)} • ${esc(d)} • weight ${esc(w)} • id ${esc(a.id_assessment)}`;
}

async function go() {
  const user_id = document.getElementById('user_id').value.trim();
  const course = document.getElementById('course').value.trim();
  const model = document.getElementById('model').value;
  const k = document.getElementById('k').value.trim();

  const out = document.getElementById('out');
  const info = document.getElementById('info');
  const summary = document.getElementById('summary');

  out.innerHTML = "<p class='text-muted'>Loading...</p>";
  info.textContent = "";
  summary.innerHTML = "";

  const url = `/api/recommend?user_id=${encodeURIComponent(user_id)}&course_session_id=${encodeURIComponent(course)}&model=${encodeURIComponent(model)}&k=${encodeURIComponent(k)}`;
  const res = await fetch(url);
  const json = await res.json();

  if (json.error) {
    out.innerHTML = `<p class='text-danger'>${esc(json.error)}</p>`;
    return;
  }

  info.textContent = `history_len=${json.history_len} | model=${json.model} | k=${json.k}`;

  // summary blocks
  const c = json.course || {};
  const p = json.user_progress || {};
  const upcoming = json.upcoming_assessments || [];

  const len = (c.length_days === null || c.length_days === undefined) ? "N/A" : (c.length_days + " days");
  const avg = (p.avg_score === null || p.avg_score === undefined) ? "N/A" : (Math.round(p.avg_score * 10)/10);

  summary.innerHTML = `
    <div class="row g-2 mb-2">
      <div class="col-md-6">
        <div class="card">
          <div class="card-body">
            <div class="fw-semibold mb-1">Course info</div>
            <div class="text-muted small">Course: <span class="mono">${esc(c.course_session_id || "")}</span></div>
            <div class="text-muted small">Length: ${esc(len)} • #assessments: ${esc(c.num_assessments ?? "N/A")}</div>
          </div>
        </div>
      </div>
      <div class="col-md-6">
        <div class="card">
          <div class="card-body">
            <div class="fw-semibold mb-1">User progress (assessments)</div>
            <div class="text-muted small">Submitted: ${esc(p.submitted_assessments ?? 0)} • Avg score: ${esc(avg)}</div>
          </div>
        </div>
      </div>
    </div>

    <div class="card mb-2">
      <div class="card-body">
        <div class="fw-semibold mb-2">Upcoming assessments (top 5)</div>
        ${
          upcoming.length === 0
          ? "<div class='text-muted small'>No assessments found for this course.</div>"
          : "<ul class='mb-0 small'>" + upcoming.map(a => `<li>${fmtAssess(a)}</li>`).join("") + "</ul>"
        }
      </div>
    </div>
  `;

  // recommendations
  const recs = json.recommendations || [];
  if (recs.length === 0) {
    out.innerHTML = "<p class='text-muted'>No recommendations.</p>";
    return;
  }

  out.innerHTML = recs.map((r, idx) => `
    <div class="card card-item">
      <div class="card-body d-flex justify-content-between align-items-center">
        <div>
          <span class="me-1 text-muted">#${idx+1}</span>
          <span class="icon">${icon(r.activity_type)}</span>
          <strong>${esc(r.display_name || ("Item " + r.item_id))}</strong>
          <span class="badge bg-secondary badge-type ms-2">${esc(r.activity_type)}</span>
        </div>
        <small class="text-muted">${esc(r.week)}</small>
      </div>
    </div>
  `).join("");
}

async function sample() {
  const res = await fetch("/api/sample");
  const json = await res.json();
  document.getElementById('user_id').value = json.user_id;
  document.getElementById('course').value = json.course_session_id;
}
</script>
</body>
</html>
"""
