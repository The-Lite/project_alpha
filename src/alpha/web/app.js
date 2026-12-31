// PanierPilot. The server sends facts, this file shows them.
//
// The shopping list lives here only. It changes in setQuantity(), which is
// called by buttons and nothing else: no server answer can add a product.

import { drawing } from "./art.js";
import { TEXTS } from "./i18n.js";

const $ = (id) => document.getElementById(id);

const storage = {
  read(key, fallback) {
    try { return JSON.parse(localStorage.getItem(`panierpilot.${key}`)) ?? fallback; }
    catch { return fallback; }
  },
  write(key, value) {
    try { localStorage.setItem(`panierpilot.${key}`, JSON.stringify(value)); return true; }
    catch { return false; /* Private browsing or no space left: the page still works. */ }
  },
};

const state = {
  lang: storage.read("lang", "en"),
  name: storage.read("name", ""),
  thread: storage.read("thread", null),
  // offer id -> { card, quantity, gone }
  list: new Map(storage.read("list", [])),
  flyer: null,
  // The day the conversation started, as YYYY-MM-DD.
  started: storage.read("started", null),
  // Saved flyers, newest first: { id, date, flyer }. The id is the thread.
  saved: storage.read("saved", []),
  // The saved flyer on screen, instead of the current one.
  opened: null,
  busy: false,
};

const t = () => TEXTS[state.lang];

// ------------------------------------------------------------
// Helpers
// ------------------------------------------------------------

// Children that are strings become text nodes, never HTML.
function h(tag, props = {}, ...children) {
  const element = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "onclick") element.addEventListener("click", value);
    else if (key === "class") element.className = value;
    else element.setAttribute(key, value === true ? "" : value);
  }
  element.append(...children.flat().filter((child) => child !== null && child !== undefined && child !== false));
  return element;
}

const button = (label, onclick, props = {}) => h("button", { type: "button", onclick, ...props }, label);

function money(cents) {
  const amount = `${Math.floor(cents / 100)}${state.lang === "fr" ? "," : "."}${String(cents % 100).padStart(2, "0")}`;
  return state.lang === "fr" ? `${amount} $` : `$${amount}`;
}

function bigPrice(cents, unit) {
  const dollars = String(Math.floor(cents / 100));
  const rest = String(cents % 100).padStart(2, "0");
  const spoken = money(cents) + (unit ? `/${unit}` : "");
  return h("span", { class: "price", role: "img", "aria-label": spoken },
    state.lang === "en" && h("small", {}, "$"),
    h("b", {}, dollars),
    h("span", { class: "cents" },
      h("sup", {}, state.lang === "fr" ? `${rest} $` : rest),
      unit && h("sub", {}, `/${unit}`)));
}

function date(iso) {
  // Noon avoids a day shift from the time zone.
  return new Date(`${iso}T12:00:00`).toLocaleDateString(
    state.lang === "fr" ? "fr-CA" : "en-CA", { day: "numeric", month: "long", year: "numeric" });
}

function today() {
  const now = new Date();
  return [now.getFullYear(), now.getMonth() + 1, now.getDate()].map((n) => String(n).padStart(2, "0")).join("-");
}

const EMPTY = { matches: [], comparisons: [], alternatives: [], unavailable: [], strategy: null };
const shownFlyer = () => state.opened?.flyer ?? state.flyer ?? EMPTY;

const packageText = (card) => (card.sold_by_weight ? t().byWeight : card.unit);
const unitText = (card) => card.unit_price && `${money(card.unit_price.cents)}/${card.unit_price.unit}`;

function art(card) {
  const holder = h("span", { class: "art" });
  const fallback = () => { holder.innerHTML = drawing(card.name); };
  if (card.art_url) {
    const image = h("img", { src: card.art_url, alt: "", loading: "lazy" });
    image.addEventListener("error", fallback);
    holder.append(image);
  } else fallback();
  return holder;
}

let toastTimer;
function toast(text) {
  $("toast").textContent = text;
  $("toast").classList.add("shown");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $("toast").classList.remove("shown"), 2600);
}

// Keep the element of every item that did not change, so an update never
// redraws, moves or re-animates the rest of the flyer.
function reconcile(container, items, keyOf, render) {
  const old = new Map([...container.children].map((node) => [node.dataset.key, node]));
  const fresh = [];
  items.forEach((item, position) => {
    const key = keyOf(item);
    const signature = state.lang + JSON.stringify(item);
    let node = old.get(key);
    if (!node || node.signature !== signature) {
      const replacement = render(item);
      replacement.dataset.key = key;
      replacement.signature = signature;
      if (node) node.replaceWith(replacement);
      else {
        replacement.classList.add("arriving");
        replacement.style.setProperty("--delay", `${Math.min(fresh.length, 6) * 70}ms`);
        fresh.push(replacement);
      }
      node = replacement;
    }
    old.delete(key);
    if (container.children[position] !== node) container.insertBefore(node, container.children[position] ?? null);
  });
  old.forEach((node) => node.remove());
  return fresh;
}

// ------------------------------------------------------------
// Shopping list
// ------------------------------------------------------------

function setQuantity(card, quantity) {
  if (quantity > 0) state.list.set(card.offer_id, { card, quantity: Math.min(quantity, 99) });
  else state.list.delete(card.offer_id);
  storage.write("list", [...state.list]);
  refreshList();
}

function listControl(card) {
  const control = h("div", { class: "control" });
  control.card = card;
  fillControl(control);
  return control;
}

function fillControl(control) {
  const { card } = control;
  const quantity = state.list.get(card.offer_id)?.quantity ?? 0;
  if (control.quantity === quantity && control.lang === state.lang) return;
  const focused = control.contains(document.activeElement);
  control.quantity = quantity;
  control.lang = state.lang;
  control.replaceChildren(...(quantity
    ? [
        button("−", () => setQuantity(card, quantity - 1), { "aria-label": `${t().less}: ${card.name}` }),
        h("span", {}, h("b", {}, String(quantity)), ` ${t().inList}`),
        button("+", () => setQuantity(card, quantity + 1), { "aria-label": `${t().more}: ${card.name}` }),
      ]
    : [button(t().add, () => { setQuantity(card, 1); toast(t().added(card.name)); },
        { class: "add", "aria-label": t().addLabel(card.name, card.store_name) })]));
  control.classList.toggle("added", quantity > 0);
  if (focused) control.querySelector("button:last-child").focus();
}

function refreshList() {
  document.querySelectorAll(".control").forEach(fillControl);
  document.querySelectorAll(".add-plan").forEach((node) => node.refresh());

  const entries = [...state.list.values()];
  $("list-count").textContent = entries.reduce((sum, entry) => sum + entry.quantity, 0);

  if (!entries.length) {
    $("list-body").replaceChildren(h("p", { class: "list-empty" }, t().listEmpty));
    return;
  }

  const stores = new Map();
  for (const entry of entries) {
    const name = entry.card.store_name;
    stores.set(name, [...(stores.get(name) ?? []), entry]);
  }

  let total = 0;
  let unpriced = false;
  const groups = [...stores].map(([name, lines]) => h("section", { class: "list-store" },
    h("h3", {}, name),
    h("ul", {}, lines.map(({ card, quantity, gone }) => {
      const priced = !gone && card.pay_cents !== null;
      if (priced) total += card.pay_cents * quantity;
      else if (!gone) unpriced = true;
      return h("li", { class: gone && "gone" },
        art(card),
        h("div", {},
          h("strong", {}, card.name),
          h("span", {}, [card.brand, packageText(card)].filter(Boolean).join(", ")),
          card.matched_store_name && h("span", { class: "matched" }, matchedText(card)),
          gone ? button(t().remove, () => setQuantity(card, 0), { class: "quiet" }) : listControl(card)),
        h("b", {}, gone ? t().gone
          : priced ? (card.pay_estimated ? "≈ " : "") + money(card.pay_cents * quantity)
          : `${money(card.price_cents)}/${card.unit}`));
    }))));

  $("list-body").replaceChildren(...groups, h("footer", {},
    h("div", {}, h("span", {}, t().estimatedTotal), h("strong", {}, money(total))),
    h("p", {}, unpriced && `${t().plusWeight}. `, t().listNote)));
}

// A saved list may be older than the catalogue: read its offers again.
async function refreshSavedList() {
  if (!state.list.size) return;
  const query = new URLSearchParams([...state.list.keys()].map((id) => ["ids", id]));
  const response = await fetch(`/api/offers?${query}`);
  if (!response.ok) return;
  const current = await response.json();
  for (const [id, entry] of state.list) {
    // An offer id contains its price, so a changed price is another offer.
    entry.gone = !(id in current);
    if (!entry.gone) entry.card = { ...current[id], pay_cents: entry.card.pay_cents, pay_estimated: entry.card.pay_estimated, matched_store_name: entry.card.matched_store_name };
  }
  refreshList();
}

// ------------------------------------------------------------
// Flyer
// ------------------------------------------------------------

function referenceText(card) {
  const reference = card.reference;
  if (!reference) return t().references.none();
  const printed = reference.printed_price_cents !== null ? money(reference.printed_price_cents) : "";
  return t().references[reference.status](reference.page, printed);
}

const referenceLine = (card) =>
  h("p", { class: `reference ${card.reference?.status ?? "none"}` }, referenceText(card));

// Covers its whole card. The other buttons sit above it.
const opener = (card) => button("", (event) => openViewer(card, event.currentTarget),
  { class: "opener", "aria-label": t().openLabel(card.name, card.store_name) });

const priceTag = (card) => h("div", { class: "tag" }, bigPrice(card.price_cents, card.sold_by_weight ? card.unit : null));

const matchedText = (card) =>
  t().priceMatched((card.pay_estimated ? "≈ " : "") + money(card.pay_cents), card.matched_store_name);

// A product the optimizer chose, at the price really paid.
function productCard({ offer: card }) {
  return h("article", { class: "product" },
    opener(card),
    h("div", { class: "stage" }, art(card), h("div", { class: "tag" }, bigPrice(card.pay_cents))),
    h("div", { class: "copy" },
      h("h4", {}, card.name),
      h("p", { class: "facts" }, [card.brand, card.unit && !card.sold_by_weight && card.unit].filter(Boolean).join(", ")),
      card.pay_estimated && h("p", { class: "facts" }, t().estimatedAt(`${money(card.price_cents)}/${card.unit}`)),
      card.matched_store_name && h("p", { class: "matched" }, matchedText(card)),
      h("div", { class: "actions" }, listControl(card))));
}

// Bought at one store, at the price of another: show both prices.
const matchedComparison = (flyer, line) => flyer.comparisons.find((item) =>
  item.price_matched && item.offers[item.against].offer_id === line.offer.offer_id);

const withComparisons = (flyer) => (flyer.strategy?.stores ?? []).map((store) => ({
  ...store, lines: store.lines.map((line) => ({ ...line, comparison: matchedComparison(flyer, line) })),
}));

function storeSection(store) {
  const matched = store.lines.filter((line) => line.comparison);
  const regular = store.lines.filter((line) => !line.comparison);
  return h("section", { class: "store-plan" },
    h("h3", {}, h("span", {}, store.store_name), h("b", {}, money(store.subtotal_cents))),
    matched.length > 0 && h("div", { class: "comparisons" }, matched.map((line) => comparisonCard(line.comparison))),
    regular.length > 0 && h("div", { class: "products" }, regular.map(productCard)));
}

// The server only knows the current flyer.
const whyButton = (item) => !state.opened && button(t().why,
  () => ask({ topic: "why", request_index: item.request_index, offer_id: item.offer.offer_id }),
  { class: "quiet why", "aria-label": t().whyLabel(item.offer.name) });

function comparisonCard(item) {
  const [best] = item.offers;
  const other = item.offers[item.against];
  const unit = item.basis === "per_unit" ? item.unit : null;
  const saving = money(item.saving_cents) + (unit ? `/${unit}` : "");
  const amount = shownFlyer().matches.find((match) => match.request_index === item.request_index)?.request.amount;
  const estimated = item.basis === "requested_weight";
  const rest = item.offers.map((card, i) => [card, item.prices_cents[i]])
    .filter((_, i) => i !== 0 && i !== item.against);

  const side = (card, cents, winner) => h("div", { class: winner ? "side winner" : "side" },
    opener(card),
    h("h4", {}, card.store_name),
    h("div", { class: "tag" }, bigPrice(cents, unit)));

  return h("article", { class: item.price_matched ? "comparison price-matched" : "comparison" },
    h("div", { class: "versus-product" }, art(best),
      h("div", {},
        h("p", { class: "request" }, t().askedFor(item.request_name)),
        h("h3", {}, best.name),
        h("p", { class: "facts" }, [best.brand, packageText(best)].filter(Boolean).join(", ")),
        estimated && h("p", { class: "facts" }, t().forAmount(amount)))),
    h("div", { class: "versus" }, side(other, item.prices_cents[item.against], false), side(best, item.prices_cents[0], true)),
    h("p", { class: "saving" },
      h("b", {}, (estimated ? t().saveAbout : t().save)(saving, (item.price_matched ? other : best).store_name)),
      item.saving_percent >= 5 && h("span", {}, t().percentLess(item.saving_percent))),
    item.against_in_plan && h("p", { class: "note" }, item.price_matched
      ? t().matchedInPlan(other.store_name, best.store_name, (estimated ? "≈ " : "") + money(item.prices_cents[0]) + (unit ? `/${unit}` : ""))
      : t().againstPlan(other.store_name, shownFlyer().strategy.max_stores)),
    !item.price_matched && rest.length > 0 && h("div", { class: "rest" },
      h("h4", {}, t().otherStores),
      h("ul", {}, rest.map(([card, cents]) => h("li", {},
        opener(card), h("span", {}, card.store_name), h("b", {}, money(cents) + (unit ? `/${unit}` : "")))))));
}

function alternativeCard(item) {
  const { offer: card, instead_of: before } = item;
  const differences = [
    item.different_product && item.kind !== "near_miss" && t().differentProduct,
    item.different_brand && t().differentBrand(card.brand),
    item.different_size && (card.sold_by_weight ? t().differentSizeWeight : t().differentSize(card.unit)),
  ].filter(Boolean);
  const explanation = {
    better_value: () => t().betterValue(unitText(card), unitText(before), before.name),
    constraint_relaxed: () => t().relaxed(item.request.name),
    near_miss: () => t().nearMiss(item.request.name),
  }[item.kind]();

  return h("article", { class: `alternative ${item.kind}` },
    opener(card),
    art(card),
    h("div", { class: "copy" },
      h("p", { class: "kind" }, t().kinds[item.kind]),
      h("h3", {}, card.name),
      h("p", { class: "facts" }, [card.brand, packageText(card), card.store_name].filter(Boolean).join(", ")),
      differences.length > 0 && h("ul", { class: "differences" }, differences.map((text) => h("li", {}, text))),
      h("p", {}, explanation),
      h("p", { class: item.unmet.length ? "unmet" : "meets" }, item.unmet.length
        ? t().unmet(item.unmet.map((code) => t().requirements[code])) : t().meets),
      referenceLine(card),
      h("div", { class: "actions" }, listControl(card), whyButton(item))),
    priceTag(card));
}

function unavailableText(item) {
  const { name, brand } = item.request;
  return item.status.startsWith("brand_") ? t().unavailable.brand(name, brand)
    : item.status === "constraint_mismatch" ? t().unavailable.constraint(name)
    : t().unavailable.other(name);
}

const quote = (name) => (state.lang === "fr" ? `« ${name} »` : `“${name}”`);

// Products without a price, so that none disappears without a word.
function pendingTexts(flyer) {
  const byWeight = flyer.matches.filter((match) => match.main && match.offer.pay_cents === null);
  const explained = new Set([...flyer.unavailable, ...byWeight].map((item) => item.request.name));
  const others = (flyer.strategy?.left_out ?? []).filter((name) => !explained.has(name));
  return [
    ...flyer.unavailable.map(unavailableText),
    ...byWeight.map(({ request, offer }) =>
      t().weightNeeded(request.name, `${money(offer.price_cents)}/${offer.unit}`, offer.store_name)),
    ...(others.length ? [t().leftOut(others.map(quote).join(", "))] : []),
  ];
}

function addPlanButton(plan) {
  const cards = plan.stores.flatMap((store) => store.lines.map((line) => line.offer));
  const node = button("", () => {
    cards.forEach((card) => { if (!state.list.has(card.offer_id)) setQuantity(card, 1); });
  }, { class: "primary add-plan" });
  node.refresh = () => {
    const left = cards.filter((card) => !state.list.has(card.offer_id)).length;
    node.disabled = left === 0;
    node.textContent = left ? t().addPlan(left) : t().planAdded;
  };
  node.refresh();
  return node;
}

// What was optimized, and what it costs to respect the limits.
function choicesContent(flyer) {
  const plan = flyer.strategy;
  if (!plan) return [];

  const cards = plan.stores.flatMap((store) => store.lines.map((line) => line.offer));
  const main = flyer.matches.filter((match) => match.main);
  const points = [
    (plan.proven_cheapest ? t().cheapest : t().notProven)(
      plan.max_stores, plan.budget_cents !== null && money(plan.budget_cents)),
    plan.budget_cents !== null && `${t().budgetLeft(money(plan.budget_cents - plan.total_cents))}.`,
    ...cards.filter((card) => card.matched_store_name)
      .map((card) => t().matchedChoice(card.name, card.store_name, card.matched_store_name)),
    ...main.filter((match) => match.reasons.some((reason) => reason.code === "below_amount"))
      .map((match) => t().belowAmount(match.offer.name, match.request.amount)),
  ].filter(Boolean);

  return [
    h("ul", { class: "points" }, points.map((text) => h("li", {}, text))),
    !state.opened && h("div", { class: "whys" }, main.map((match) =>
      button(t().whyLabel(match.offer.name), () => ask({ topic: "why", request_index: match.request_index, offer_id: match.offer.offer_id })))),
    h("dl", {},
      h("dt", {}, t().estimatedSaving),
      h("dd", {}, plan.saving_cents ? [h("b", {}, money(plan.saving_cents)), " ", t().savingText(plan.saving_lines)] : t().noSaving),
      h("dt", {}, t().guaranteedSaving),
      h("dd", {}, t().guaranteedText)),
    h("h3", {}, t().oneStore),
    h("p", { class: "lead" }, t().oneStoreText),
    h("ul", { class: "one-store" }, plan.single_stores.map((store) => h("li", {},
      h("span", {}, store.store_name),
      store.total_cents !== null ? h("b", {}, money(store.total_cents))
        : h("i", {}, t().missing(store.missing.map(quote).join(", ")))))),
  ].filter(Boolean);
}

// Redraw a block only when what it shows has changed.
function refill(node, facts, content) {
  const signature = state.lang + JSON.stringify(facts);
  if (node.signature === signature) return;
  node.signature = signature;
  node.replaceChildren(...content());
}

function renderMasthead(flyer) {
  const plan = flyer.strategy;
  $("flyer-title").textContent = t().flyerTitle(date(state.opened?.date ?? state.started ?? today()));
  refill($("flyer-total"), [plan?.total_cents, plan?.estimated], () => (plan
    ? [h("span", {}, plan.estimated ? t().estimatedTotal : t().total), bigPrice(plan.total_cents), h("small", {}, t().beforeTax)]
    : []));

  const saved = state.saved.find((item) => item.id === state.thread);
  const same = saved && JSON.stringify(saved.flyer) === JSON.stringify(state.flyer);
  $("save-flyer").hidden = !plan || Boolean(state.opened);
  $("save-flyer").disabled = state.busy || Boolean(same);
  $("save-flyer").textContent = same ? t().flyerSaved : saved ? t().updateFlyer : t().saveFlyer;

  $("opened").hidden = !state.opened;
  $("opened-text").textContent = t().openedText;
}

function renderFlyer(scrollToNew = false) {
  const flyer = shownFlyer();
  const plan = flyer.strategy;
  const filled = flyer.matches.length + flyer.unavailable.length > 0;

  renderMasthead(flyer);
  renderSaved();

  $("empty").hidden = filled;
  $("block-plan").hidden = !filled;
  $("block-details").hidden = !(flyer.matches.length + flyer.alternatives.length);
  // The matched ones are already in the plan above.
  const comparisons = flyer.comparisons.filter((item) => !item.price_matched);
  $("no-comparisons").hidden = flyer.comparisons.length > 0;
  $("comparisons-group").hidden = flyer.comparisons.length > 0 && !comparisons.length;
  $("alternatives-group").hidden = !flyer.alternatives.length;
  $("small-print").hidden = !filled;
  // The chat always acts on the current flyer.
  $("chips").hidden = !(state.flyer && state.flyer.matches.length + state.flyer.unavailable.length);

  const fresh = reconcile($("stores"), withComparisons(flyer), (store) => store.store, storeSection);
  const pending = pendingTexts(flyer);
  $("no-plan").hidden = Boolean(plan);
  $("no-plan").textContent = pending.length ? t().noPlan : t().noBasket;
  refill($("pending"), pending, () => pending.map((text) => h("p", { class: "unavailable" }, text)));
  refill($("add-plan"), plan?.stores, () => (plan ? [addPlanButton(plan)] : []));

  // Saved flyers have no « Why this? », so they are not the same cards.
  const mode = state.opened ? "saved|" : "";
  refill($("choices"), [mode, flyer.strategy, flyer.matches], () => choicesContent(flyer));
  reconcile($("comparisons"), comparisons,
    (item) => `${item.request_name}|${item.offers[0].name}|${item.offers[0].brand}|${item.offers[0].unit}`, comparisonCard);
  reconcile($("alternatives"), flyer.alternatives,
    (item) => `${mode}${item.request.name}|${item.request.brand ?? ""}|${item.offer.offer_id}`, alternativeCard);

  const reference = [...flyer.matches, ...flyer.alternatives].map((item) => item.offer.reference).find(Boolean);
  $("small-print").textContent = t().smallPrint(
    reference && date(reference.valid_from), reference && date(reference.valid_to));

  if (scrollToNew && fresh.length) {
    const top = fresh[0].getBoundingClientRect().top - $("flyer-scroll").getBoundingClientRect().top;
    if (top < 0 || top > $("flyer-scroll").clientHeight * 0.6) {
      $("flyer-scroll").scrollBy({ top: top - 90, behavior: "smooth" });
    }
  }
}

// ------------------------------------------------------------
// Saved flyers
// ------------------------------------------------------------

function savedItem(item) {
  const plan = item.flyer.strategy;
  const products = plan.stores.reduce((sum, store) => sum + store.lines.length, 0);
  const title = t().flyerTitle(date(item.date));

  // Two presses, because a deleted flyer cannot be brought back.
  const remove = button(t().deleteFlyer, () => {
    if (!remove.armed) {
      remove.armed = true;
      remove.textContent = t().confirmDelete;
      return;
    }
    const kept = state.saved.filter((other) => other.id !== item.id);
    if (!storage.write("saved", kept)) { toast(t().flyerNotSaved); return; }
    state.saved = kept;
    if (state.opened?.id === item.id) state.opened = null;
    renderFlyer();
    toast(t().flyerDeleted);
    ($("saved-list").querySelector("button") ?? $("flyer-scroll")).focus();
  }, { class: "quiet", "aria-label": `${t().deleteFlyer}: ${title}` });
  remove.addEventListener("blur", () => { remove.armed = false; remove.textContent = t().deleteFlyer; });

  return h("li", { class: state.opened?.id === item.id && "current" },
    button([h("strong", {}, title), h("span", {}, t().savedFacts(products, plan.stores.length))], () => openSaved(item),
      { class: "open-saved" }),
    h("b", {}, (plan.estimated ? "≈ " : "") + money(plan.total_cents)),
    remove);
}

function renderSaved() {
  $("saved-empty").hidden = state.saved.length > 0;
  refill($("saved-list"), [state.saved, state.opened?.id], () => state.saved.map(savedItem));
}

function saveFlyer() {
  if (!state.thread || !state.flyer?.strategy) return;
  const item = { id: state.thread, date: state.started ?? today(), flyer: state.flyer };
  const items = [item, ...state.saved.filter((other) => other.id !== item.id)];
  if (!storage.write("saved", items)) { toast(t().flyerNotSaved); return; }
  state.saved = items;
  renderFlyer();
  toast(t().flyerSavedDone);
}

function openSaved(item) {
  state.opened = item;
  renderFlyer();
  $("flyer").scrollIntoView();
  $("close-saved").focus({ preventScroll: true });
}

function closeSaved() {
  if (!state.opened) return;
  state.opened = null;
  renderFlyer();
}

// ------------------------------------------------------------
// Original store flyer
// ------------------------------------------------------------

let viewed = null;

function openViewer(card, trigger) {
  if (!card.reference) { toast(t().noFlyer); return; }
  viewed = { card, trigger, page: card.reference.page };
  // The browser's own Back button closes the store flyer too.
  history.pushState({ viewer: true }, "");
  $("viewer").hidden = false;
  $("flyer-scroll").inert = true;
  showTab("flyer");
  renderViewer();
  $("viewer-back").focus({ preventScroll: true });
}

function closeViewer() {
  if (!viewed) return;
  const { trigger } = viewed;
  viewed = null;
  $("viewer").hidden = true;
  $("flyer-scroll").inert = false;
  // The card may have been redrawn by a message sent in the meantime.
  if (trigger.isConnected) trigger.focus({ preventScroll: true });
}

function renderViewer() {
  if (!viewed) return;
  const { card, page } = viewed;
  const { reference } = card;
  const price = money(card.price_cents) + (card.sold_by_weight ? `/${card.unit}` : "");
  const printed = reference.printed_price_cents === null ? ""
    : money(reference.printed_price_cents) + (card.sold_by_weight ? `/${card.unit}` : "");

  $("viewer-back").textContent = t().back;
  $("viewer-title").textContent = t().storeFlyer(card.store_name);
  $("viewer-dates").textContent = t().validity(date(reference.valid_from), date(reference.valid_to), reference.expired);
  $("viewer-dates").classList.toggle("expired", reference.expired);
  $("viewer-status").textContent = t().viewer[reference.status](card.name, price, printed);
  $("viewer-status").className = `viewer-status ${reference.status}`;
  $("viewer-pages").replaceChildren(...reference.pages.map((_, i) =>
    button(t().page(i + 1), () => { viewed.page = i + 1; renderViewer(); },
      { "aria-current": page === i + 1 && "page" })));

  const image = $("viewer-image");
  const box = $("viewer-box");
  const highlighted = reference.box && page === reference.page;
  image.alt = `${t().storeFlyer(card.store_name)}, ${t().page(page)}`;
  box.hidden = true;

  const place = () => {
    if (!viewed || !highlighted) { $("viewer-scroll").scrollTop = 0; return; }
    const [left, top, width, height] = reference.box;
    Object.assign(box.style, {
      left: `${left * 100}%`, top: `${top * 100}%`, width: `${width * 100}%`, height: `${height * 100}%`,
    });
    box.hidden = false;
    const middle = (top + height / 2) * image.clientHeight;
    $("viewer-scroll").scrollTop = middle - $("viewer-scroll").clientHeight / 2;
  };
  image.onload = place;
  if (image.getAttribute("src") === reference.pages[page - 1] && image.complete) place();
  else image.src = reference.pages[page - 1];
}

// ------------------------------------------------------------
// Assistant
// ------------------------------------------------------------

function activityList(steps, running) {
  return h("ol", {}, steps.map((item) => {
    const counts = item.counts ?? {};
    const [name] = Object.keys(counts);
    return h("li", { class: item.seconds === undefined ? "running" : "done" },
      h("span", {}, t().steps[item.step] ?? item.step),
      name && h("i", {}, t().counts[name](counts[name], counts.products)),
      item.seconds !== undefined && h("time", {}, `${item.seconds.toFixed(item.seconds < 0.1 ? 3 : 1)} s`));
  }), running && !steps.length && h("li", { class: "running" }, h("span", {}, t().working)));
}

function activityPanel(steps, running = false) {
  const current = steps.findLast?.((item) => item.seconds === undefined) ?? steps.at(-1);
  const seconds = steps.reduce((sum, item) => sum + (item.seconds ?? 0), 0);
  return h("details", { class: running ? "activity running" : "activity", open: running },
    h("summary", {}, running
      ? (current ? t().steps[current.step] ?? current.step : t().working)
      : t().activity(steps.length, seconds.toFixed(1))),
    activityList(steps, running));
}

function proposalCard({ offer: card, quantity }) {
  const approve = button(t().approve(quantity), () => {
    setQuantity(card, quantity);
    approve.disabled = true;
    approve.textContent = t().approved;
  }, { class: "primary" });
  return h("div", { class: "proposal" }, art(card),
    h("p", {}, h("strong", {}, t().proposal(quantity, card.name, card.store_name)), t().nothingAdded), approve);
}

// Thumbs, then an optional comment. Saved on the trace of this reply.
function feedbackBar(message) {
  const status = h("span", { role: "status" });
  const comment = h("input", { maxlength: 1000, placeholder: t().feedback.comment, "aria-label": t().feedback.comment });
  const form = h("form", { hidden: true }, comment, h("button", { type: "submit", class: "quiet" }, t().send));
  const choices = [[true, "👍", t().feedback.good], [false, "👎", t().feedback.bad]].map(([value, icon, label]) =>
    button(icon, () => save(value), { title: label, "aria-label": label, "aria-pressed": String(message.feedback === value) }));

  async function save(value, text = null) {
    choices.forEach((node) => { node.disabled = true; });
    let saved = false;
    try {
      saved = (await post("feedback", { trace_id: message.trace_id, value, comment: text })).ok;
    } catch { /* Said below. The conversation goes on. */ }
    choices.forEach((node) => { node.disabled = false; });
    status.textContent = saved ? t().feedback.thanks : t().feedback.failed;
    if (!saved) return;
    message.feedback = value;
    choices.forEach((node, i) => node.setAttribute("aria-pressed", String(value === (i === 0))));
    form.hidden = text !== null;
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (comment.value.trim()) save(message.feedback, comment.value.trim());
  });
  return h("div", { class: "feedback" }, choices, status, form);
}

function bubble(message) {
  return h("div", { class: `bubble ${message.role}${message.failed ? " failed" : ""}` },
    message.activity?.length > 0 && activityPanel(message.activity),
    h("p", {}, message.text),
    message.notes?.map((note) => h("p", { class: "note" }, note)),
    message.proposals?.map(proposalCard),
    message.trace_id && feedbackBar(message));
}

function say(node) {
  $("messages").append(node);
  $("messages").scrollTo({ top: $("messages").scrollHeight, behavior: "smooth" });
  return node;
}

const sayError = (code) => say(bubble({ role: "assistant", text: t().errors[code], failed: true }));

// Settled once the saved conversation has been read, or found missing.
let restored = Promise.resolve();

async function newConversation() {
  const response = await fetch("/api/conversations", { method: "POST" });
  if (!response.ok) throw new Error("conversation");
  state.thread = (await response.json()).id;
  storage.write("thread", state.thread);
  state.started = today();
  storage.write("started", state.started);
}

function setBusy(busy) {
  state.busy = busy;
  $("send").disabled = busy;
  $("flyer").setAttribute("aria-busy", busy);
  $("chips").querySelectorAll("button").forEach((node) => { node.disabled = busy; });
  $("new-flyer").disabled = busy;
  renderMasthead(shownFlyer());
}

async function* readLines(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const lines = (rest + value).split("\n");
    rest = lines.pop();
    for (const line of lines) if (line) yield JSON.parse(line);
  }
}

async function post(path, body) {
  return fetch(`/api/conversations/${state.thread}/${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...body, lang: state.lang }),
  });
}

// Returns true when the same message can simply be sent again.
async function refused(response) {
  if (response.status !== 404) {
    sayError({ 409: "busy", 503: "setup" }[response.status] ?? "turn");
    return false;
  }
  // Conversations live in the server's memory: it was restarted. With an
  // empty flyer nothing was lost. Otherwise the message may refer to
  // products the new conversation does not know, so the user decides.
  await newConversation();
  if (!state.flyer?.matches.length && !state.flyer?.unavailable.length) return true;
  sayError("restarted");
  return false;
}

function sayUnreachable(text) {
  const retry = button(t().retry, () => {
    if (state.busy) return;
    node.remove();
    send(text, true);
  }, { class: "primary retry" });
  const node = say(bubble({ role: "assistant", text: t().errors.network, failed: true }));
  node.append(retry);
}

async function send(text, again = false) {
  if (state.busy || !text.trim()) return;
  closeSaved();
  setBusy(true);
  if (!again) say(bubble({ role: "user", text }));
  const steps = [];
  let panel = say(h("div", { class: "bubble assistant pending" }, activityPanel(steps, true)));
  let answered = false;
  let resend = false;

  const redraw = () => {
    const open = panel.querySelector("details").open;
    panel.replaceChildren(activityPanel(steps, true));
    panel.querySelector("details").open = open;
    $("messages").scrollTop = $("messages").scrollHeight;
  };

  try {
    await restored;
    if (!state.thread) await newConversation();
    const response = await post("messages", { text });
    if (!response.ok) {
      panel.remove();
      answered = true;
      resend = await refused(response);
      return;
    }
    for await (const event of readLines(response)) {
      if (event.type === "step" && event.state === "running") { steps.push({ step: event.step }); redraw(); }
      else if (event.type === "step") { steps.at(-1).seconds = event.seconds; redraw(); }
      else if (event.type === "reply") {
        answered = true;
        panel.remove();
        say(bubble(event.message));
        state.flyer = event.flyer;
        renderFlyer(true);
      }
    }
    if (!answered) { panel.remove(); sayError("turn"); }
  } catch (error) {
    panel.remove();
    console.error(error);
    if (!answered) sayUnreachable(text);
  } finally {
    setBusy(false);
    if (resend) send(text, true);
  }
}

// Answered from the flyer, without the LLM.
async function ask(question) {
  if (state.busy || !state.thread) return;
  closeSaved();
  showTab("chat");
  $("list").hidden = true;
  setBusy(true);
  try {
    const response = await post("questions", question);
    if (response.ok) say(bubble(await response.json()));
    else await refused(response);
  } catch {
    sayError("network");
  } finally {
    setBusy(false);
  }
}

// ------------------------------------------------------------
// Page
// ------------------------------------------------------------

function showTab(name) {
  $("app").dataset.tab = name;
  $("tabs").querySelectorAll("button").forEach((node) =>
    node.setAttribute("aria-current", node.dataset.tab === name));
}

function renderTexts() {
  document.documentElement.lang = state.lang;
  document.querySelectorAll("[data-t]").forEach((node) => { node.textContent = t()[node.dataset.t]; });
  document.querySelectorAll("[data-lang-toggle]").forEach((node) => {
    node.textContent = t().otherLanguage;
    node.lang = state.lang === "fr" ? "en" : "fr";
  });
  $("change-name").textContent = t().preparedFor(state.name);
  $("change-name").title = t().changeName;
  $("message").placeholder = t().placeholder;
  $("examples").replaceChildren(...t().examples.map((text) => button(text, () => { showTab("chat"); send(text); })));
  $("chips").replaceChildren(...Object.entries(t().chips).map(([topic, label]) => button(label, () => ask({ topic }))));
  renderFlyer();
  renderViewer();
  refreshList();
}

function greet() {
  $("messages").replaceChildren(bubble({ role: "assistant", text: t().hello(state.name) }));
}

function enterApp() {
  $("welcome").classList.add("leaving");
  $("welcome").inert = true;
  $("app").inert = false;
  $("app").classList.add("entered");
  if (!$("messages").children.length) greet();
}

async function restore() {
  if (!state.thread) return;
  const response = await fetch(`/api/conversations/${state.thread}`);
  if (!response.ok) { state.thread = null; return; }
  const saved = await response.json();
  state.flyer = saved.flyer;
  if (saved.messages.length) {
    const typed = [...$("messages").children].slice(1);
    greet();
    $("messages").append(...saved.messages.map(bubble), ...typed);
    $("messages").scrollTop = $("messages").scrollHeight;
  }
}

function connect() {
  document.querySelectorAll("[data-lang-toggle]").forEach((node) => node.addEventListener("click", () => {
    state.lang = state.lang === "fr" ? "en" : "fr";
    storage.write("lang", state.lang);
    renderTexts();
    if ($("messages").children.length === 1) greet();
  }));

  $("welcome-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const name = $("name").value.trim();
    if (!name) { $("name").focus(); return; }
    const changed = name !== state.name;
    state.name = name;
    storage.write("name", name);
    if (changed && $("messages").children.length === 1) greet();
    renderTexts();
    enterApp();
    if (matchMedia("(min-width: 900px)").matches) $("message").focus({ preventScroll: true });
  });

  $("change-name").addEventListener("click", () => {
    $("welcome").classList.remove("leaving");
    $("welcome").inert = false;
    $("app").inert = true;
    $("name").value = state.name;
    $("name").focus();
  });

  const message = $("message");
  const fit = () => { message.style.height = "auto"; message.style.height = `${Math.min(message.scrollHeight + 3, 140)}px`; message.style.overflowY = message.scrollHeight > 140 ? "auto" : "hidden"; };
  message.addEventListener("input", fit);
  message.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("composer").requestSubmit(); }
  });
  $("composer").addEventListener("submit", (event) => {
    event.preventDefault();
    if (state.busy) return;
    const text = message.value;
    message.value = "";
    fit();
    send(text);
  });

  $("new-flyer").addEventListener("click", async () => {
    if (state.busy) return;
    try { await newConversation(); } catch { sayError("network"); return; }
    if (viewed) history.back();
    state.flyer = null;
    state.opened = null;
    greet();
    renderFlyer();
    $("flyer-scroll").scrollTop = 0;
    toast(t().newFlyerDone);
  });

  const closeList = () => { $("list").hidden = true; $("open-list").focus(); };
  $("open-list").addEventListener("click", () => { $("list").hidden = false; $("close-list").focus(); });
  $("close-list").addEventListener("click", closeList);

  $("save-flyer").addEventListener("click", saveFlyer);
  $("close-saved").addEventListener("click", () => {
    closeSaved();
    $("flyer").scrollIntoView();
    $("flyer-scroll").focus({ preventScroll: true });
  });

  $("viewer-back").addEventListener("click", () => history.back());
  addEventListener("popstate", closeViewer);
  addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    if (!$("list").hidden) closeList();
    else if (viewed) history.back();
  });

  $("tabs").addEventListener("click", (event) => {
    const { tab } = event.target.closest("button")?.dataset ?? {};
    if (tab) showTab(tab);
  });
}

async function main() {
  if (history.state?.viewer) history.replaceState(null, "");
  connect();
  showTab("chat");
  // Offline: the first message will say so.
  restored = Promise.all([restore(), refreshSavedList()]).then(() => renderFlyer()).catch(() => {});
  // Real drawings from the store flyers.
  $("welcome-art").append(...["EcoMax/14", "FamiliPrix/9", "EcoMax/6", "EcoMax/12", "FamiliPrix/15", "EcoMax/15", "EcoMax/4"]
    .map((path) => h("img", { src: `/api/art/${path}.png`, alt: "" })));
  renderTexts();
  $("name").value = state.name;
  if (!state.name) $("name").focus();
  await restored;
  if (state.name) enterApp();
}

main();
