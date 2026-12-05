const form = document.getElementById("predict-form");
const result = document.getElementById("result");
const range = document.getElementById("range");
const confidence = document.getElementById("confidence");
const statusMsg = document.getElementById("status");
const submitBtn = form.querySelector('button[type="submit"]');

let isSubmitting = false;
let thinkingTimer;

// "Thinking..." always takes the width of three dots (unused ones are invisible), so the
// right-aligned word doesn't shift left as dots are added
function showThinking(dots) {
  const shown = document.createElement("span");
  shown.textContent = ".".repeat(dots);
  const pad = document.createElement("span");
  pad.textContent = ".".repeat(3 - dots);
  pad.style.visibility = "hidden";
  result.replaceChildren("Thinking", shown, pad);
}

function startThinkingAnimation() {
  let dots = 1;
  statusMsg.textContent = "";
  range.hidden = true;
  confidence.hidden = true;
  showThinking(dots);
  result.classList.add("loading");

  thinkingTimer = setInterval(() => {
    dots = (dots % 3) + 1;
    showThinking(dots);
  }, 450);
}

function stopThinkingAnimation() {
  clearInterval(thinkingTimer);
  thinkingTimer = undefined;
  result.classList.remove("loading");
}

// define current year
const currentYear = new Date().getFullYear();

// define the arrays users can select from
const CONDS = ['Good', 'Excellent', 'New', 'Fair', 'Like new', 'Salvage']; // conditions
const DRIVES = ['Rwd', '4wd', 'Fwd']; // rear, 4, front wheel drive
const STATES = [
    'AL', 'AK', 'AZ', 'AR', 'CA', 'CO', 'CT', 'DC', 'DE', 'FL', 
    'GA', 'HI', 'ID', 'IL', 'IN', 'IA', 'KS', 'KY', 'LA', 'ME', 
    'MD', 'MA', 'MI', 'MN', 'MS', 'MO', 'MT', 'NC', 'NE', 'NV', 
    'NJ', 'NM', 'NY', 'NH', 'ND', 'OH', 'OK', 'OR', 'PA', 'RI', 
    'SC', 'SD', 'TN', 'TX', 'UT', 'VT', 'VA', 'WA', 'WV', 'WI', 'WY'
    ];
const COLORS = ['Black', 'Silver', 'Grey', 'Red', 'Blue', 'White', 'Brown', 'Yellow', 'Green', 'Orange', 'Purple', 'Custom',]
const TYPE = ['Sedan', 'Coupe', 'Suv', 'Pickup', 'Other', 'Hatchback', 'Mini-van', 'Offroad', 'Convertible', 'Wagon', 'Van', 'Bus']
const FUEL = ['Gas', 'Hybrid', 'Electric', 'Diesel', 'Other']

// populate each dropdown
const DROPDOWNS = {
    condition: CONDS,
    drive: DRIVES,
    state: STATES,
    color: COLORS,
    type: TYPE,
    fuel: FUEL
};

Object.entries(DROPDOWNS).forEach(([id,values]) => {
    // select each id
    const select = document.getElementById(id);
    // get each of the values
    values.forEach(v =>{
        const opt = document.createElement("option");
        opt.value = v;
        opt.textContent = v;
        select.appendChild(opt);
    });
});

// the model was trained with these fields often missing, so "Not sure" is a real answer
["condition", "drive", "color"].forEach(id => {
    const opt = document.createElement("option");
    opt.value = "unknown";
    opt.textContent = "Not sure";
    document.getElementById(id).appendChild(opt);
});

// the model covers model years 2000 and newer
const MIN_YEAR = 2000;
const MAX_YEAR = currentYear + 1;
const yearInput = document.getElementById("year");
const yearError = document.getElementById("year-error");
yearInput.min = MIN_YEAR;
yearInput.max = MAX_YEAR;

function yearProblem(submitting = false) {
  const raw = yearInput.value.trim();
  if (!raw || (raw.length < 4 && !submitting)) return "";   // empty or still typing
  const y = Number(raw);
  if (y < MIN_YEAR) return `Too old — must be ${MIN_YEAR} or newer.`;
  if (y > MAX_YEAR) return `Too new — latest is ${MAX_YEAR}.`;
  return "";
}

function showYearProblem(submitting = false) {
  const msg = yearProblem(submitting === true);
  yearInput.setCustomValidity(msg);        // blocks submit while the year is out of range
  yearInput.setAttribute("aria-invalid", msg ? "true" : "false");
  yearError.textContent = msg;
  yearError.hidden = !msg;
  return msg;
}

yearInput.addEventListener("input", showYearProblem);
// show our inline message instead of the browser's tooltip when submit is blocked
yearInput.addEventListener("invalid", (e) => {
  if (showYearProblem(true)) e.preventDefault();
});


// ---------- make / model suggestions ----------
// car_names.json is written by the training script: every make, and each make's models (most listings
// first) spelled the way the model knows them. Suggestions only help - any text can still be submitted.
const MAX_SUGGESTIONS = 8;
let carNames = null;   // { makes: { key: { name, models: [...] } }, aliases: { "chevy": "chevrolet", ... } }
fetch("car_names.json")
  .then((r) => r.json())
  .then((d) => { carNames = d; })
  .catch(() => {});   // no suggestions, everything else still works

// compare ignoring case, spaces and hyphens: "f150" finds "F-150", "crv" finds "CR-V"
const squash = (s) => s.toLowerCase().replace(/[^a-z0-9]/g, "");

function makeKey(text) {
  if (!carNames) return null;
  const t = text.trim().toLowerCase();
  if (carNames.aliases[t]) return carNames.aliases[t];
  return Object.keys(carNames.makes).find(
    (k) => squash(k) === squash(t) || squash(carNames.makes[k].name) === squash(t)) || null;
}

function makeNames(typed) {
  if (!carNames) return [];
  const names = Object.values(carNames.makes).map((m) => m.name).sort((a, b) => a.localeCompare(b));
  const q = squash(typed);
  const viaAlias = Object.entries(carNames.aliases)   // "chevy" -> Chevrolet
    .filter(([alias]) => q && squash(alias).startsWith(q))
    .map(([, key]) => carNames.makes[key].name);
  return rank(names, typed, viaAlias);
}

function modelNames(typed) {
  const key = makeKey(document.getElementById("manufacturer").value);
  return key ? rank(carNames.makes[key].models, typed) : [];
}

// names starting with what's typed first, then names with a later word starting with it ("cherokee")
function rank(names, typed, extra = []) {
  const q = squash(typed);
  if (!q) return names.slice(0, MAX_SUGGESTIONS);
  const starts = names.filter((n) => squash(n).startsWith(q));
  const words = names.filter((n) => !starts.includes(n) &&
    n.split(/[\s-]+/).slice(1).some((w) => squash(w).startsWith(q)));
  return [...new Set([...starts, ...extra, ...words])].slice(0, MAX_SUGGESTIONS);
}

function setUpSuggestions(input, getNames, onChoose) {
  const list = document.getElementById(input.getAttribute("aria-controls"));
  let items = [];
  let active = -1;

  function close() {
    list.hidden = true;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
    active = -1;
  }

  function highlight(i) {
    active = i;
    [...list.children].forEach((li, n) => li.setAttribute("aria-selected", n === i ? "true" : "false"));
    if (i >= 0) {
      input.setAttribute("aria-activedescendant", list.children[i].id);
      list.children[i].scrollIntoView({ block: "nearest" });
    }
  }

  function render() {
    if (document.activeElement !== input) return close();   // only the field being typed in shows a list
    items = getNames(input.value);
    // nothing to offer, or the only suggestion is already exactly what's typed
    if (!items.length || (items.length === 1 && squash(items[0]) === squash(input.value))) return close();
    const typed = input.value.trim().toLowerCase();
    list.replaceChildren(...items.map((name, i) => {
      const li = document.createElement("li");
      li.id = `${list.id}-${i}`;
      li.setAttribute("role", "option");
      li.dataset.name = name;
      const at = typed ? name.toLowerCase().indexOf(typed) : -1;
      if (at >= 0) {   // bold the typed part
        const b = document.createElement("b");
        b.textContent = name.slice(at, at + typed.length);
        li.append(name.slice(0, at), b, name.slice(at + typed.length));
      } else {
        li.textContent = name;
      }
      return li;
    }));
    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
    highlight(-1);
  }

  function choose(name) {
    input.value = name;
    close();
    if (onChoose) onChoose(name);
  }

  input.addEventListener("input", render);
  input.addEventListener("focus", render);
  input.addEventListener("blur", close);
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (list.hidden) return render();
      // cycle through the suggestions and back to "none" (-1, the typed text)
      let next = active + (e.key === "ArrowDown" ? 1 : -1);
      if (next >= items.length) next = -1;
      if (next < -1) next = items.length - 1;
      highlight(next);
    } else if (e.key === "Enter" && !list.hidden && active >= 0) {
      e.preventDefault();   // pick the suggestion instead of submitting the form
      choose(items[active]);
    } else if (e.key === "Escape" && !list.hidden) {
      e.preventDefault();
      close();
    }
  });
  // mousedown (not click) so the input keeps focus and doesn't close the list first
  list.addEventListener("mousedown", (e) => {
    const li = e.target.closest("li");
    if (!li) return;
    e.preventDefault();
    choose(li.dataset.name);
  });
}

const modelInput = document.getElementById("model");
setUpSuggestions(document.getElementById("manufacturer"), makeNames, () => modelInput.focus());
setUpSuggestions(modelInput, modelNames);

// below this many listings of the same make + model (within 2 model years), estimates get
// noticeably less accurate, so the note turns into a warning
const FEW_LISTINGS = 10;

function showConfidence(n) {
  if (!Number.isInteger(n)) return;   // older API versions don't send it
  const count = n.toLocaleString("en-US");
  if (n === 0) {
    confidence.textContent = "No similar listings found. Check the make and model spelling; treat this as a rough guide.";
  } else if (n < FEW_LISTINGS) {
    confidence.textContent = `Only ${count} similar listing${n === 1 ? "" : "s"}. Treat this as a rough guide.`;
  } else {
    confidence.textContent = `Based on ${count} similar listings`;
  }
  confidence.classList.toggle("low", n < FEW_LISTINGS);
  confidence.hidden = false;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  if (isSubmitting) {
    return;
  }

  isSubmitting = true;
  submitBtn.disabled = true;

  // calculate age
  const yearValue = Number(document.getElementById("year").value);
  const age = Math.max(0, currentYear - yearValue);

  const payload = {
    age: age, // calculated above
    manufacturer: document.getElementById("manufacturer").value.toLowerCase(),
    model: document.getElementById("model").value.toLowerCase(),
    trim: document.getElementById("trim").value.toLowerCase(),
    condition: document.getElementById("condition").value.toLowerCase(),
    fuel: document.getElementById("fuel").value.toLowerCase(),
    odometer: Number(document.getElementById("odometer").value),
    drive: document.getElementById("drive").value.toLowerCase(),
    type: document.getElementById("type").value.toLowerCase(),
    paint_color: document.getElementById("color").value.toLowerCase(),
    state: document.getElementById("state").value.toLowerCase()
  };

  startThinkingAnimation();

  try {
    const res = await fetch("https://car-price-model.fly.dev/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await res.json();
    const price = Math.round(data.predicted_price / 100) * 100;   // nearest $100, like the ± range
    if (!Number.isFinite(price)) throw new Error("Bad response");
    result.textContent = `$${price.toLocaleString("en-US")}`;
    // typical range (70% of similar private-seller listings); older API versions don't send it
    const plusMinus = Math.round(data.plus_minus);
    if (Number.isFinite(plusMinus) && plusMinus > 0) {
      range.textContent = `± $${plusMinus.toLocaleString("en-US")}`;
      range.hidden = false;
    }
    showConfidence(data.similar_listings);
  } catch (error) {
    result.textContent = "—";
    statusMsg.textContent = "Something went wrong. Please try again.";
  } finally {
    stopThinkingAnimation();
    isSubmitting = false;
    submitBtn.disabled = false;
  }
});