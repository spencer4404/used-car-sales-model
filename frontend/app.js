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