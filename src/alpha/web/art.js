// Generic drawings, for products that no store flyer illustrates.
// Same flat style as the flyer art. The markup is built from the constants
// below only: product names choose a drawing, they are never written into it.

const shadow = '<ellipse cx="100" cy="183" rx="72" ry="7" fill="#173c32" opacity=".12"/>';
const svg = (body) =>
  `<svg viewBox="0 0 200 200" aria-hidden="true" focusable="false">${shadow}${body}</svg>`;

const repeat = (points, draw) => points.map(([x, y], i) => draw(x, y, i)).join("");

const tray = (food) => svg(
  `<rect x="14" y="58" width="172" height="118" rx="22" fill="#dfe5ea" stroke="#b4bec7" stroke-width="3"/>
   <rect x="27" y="70" width="146" height="94" rx="15" fill="#fff"/>${food}`);

const cuts = (fill, edge) => tray(repeat([[66, 112], [108, 124], [142, 104]], (x, y) =>
  `<ellipse cx="${x}" cy="${y}" rx="33" ry="26" fill="${fill}" stroke="${edge}" stroke-width="3"/>
   <ellipse cx="${x - 9}" cy="${y - 9}" rx="10" ry="5" fill="#fff" opacity=".4"/>`));

const strips = (fill, edge) => tray(repeat([[40, 82], [40, 103], [40, 124], [40, 145]], (x, y) =>
  `<rect x="${x}" y="${y}" width="120" height="15" rx="7" fill="${fill}"/>
   <rect x="${x + 8}" y="${y + 5}" width="104" height="4" rx="2" fill="${edge}"/>`));

const wings = (fill, edge) => tray(repeat([[62, 98], [108, 92], [82, 134], [134, 130]], (x, y, i) =>
  `<g transform="rotate(${i * 38 - 30} ${x} ${y})"><rect x="${x - 6}" y="${y - 6}" width="42" height="13" rx="6" fill="#f3e3cb"/>
   <ellipse cx="${x - 8}" cy="${y}" rx="22" ry="16" fill="${fill}" stroke="${edge}" stroke-width="3"/></g>`));

const fish = (fill, line) => tray(repeat([[100, 98], [100, 138]], (x, y) =>
  `<rect x="${x - 60}" y="${y - 16}" width="120" height="31" rx="14" fill="${fill}"/>
   <path d="M${x - 40} ${y - 13}q10 13 0 26M${x - 12} ${y - 13}q10 13 0 26M${x + 16} ${y - 13}q10 13 0 26" fill="none" stroke="${line}" stroke-width="4"/>`));

const shrimp = () => tray(repeat([[62, 100], [104, 94], [142, 112], [78, 138], [120, 140]], (x, y) =>
  `<path d="M${x - 14} ${y + 8}a16 16 0 1 1 26 4" fill="none" stroke="#f08a6c" stroke-width="11" stroke-linecap="round"/>
   <path d="M${x - 9} ${y - 8}l5 8M${x + 6} ${y - 11}l-2 9" stroke="#ffd3c4" stroke-width="3"/>`));

const sack = (fill, dark, motif, frozen = false) => svg(
  `<path d="M46 22h108l6 156q-60 8-120 0z" fill="${fill}"/><path d="M46 22h108l1 20H45z" fill="${dark}"/>
   ${frozen ? '<path d="M66 52v22M56 57l20 12M76 57L56 69" stroke="#fff" stroke-width="3.500" stroke-linecap="round"/>' : ""}
   <ellipse cx="100" cy="112" rx="44" ry="41" fill="#fff"/>${motif}`);

const dots = (colours) => repeat(
  [[80, 98], [100, 90], [119, 99], [74, 117], [95, 112], [115, 119], [88, 134], [108, 137], [127, 113]],
  (x, y, i) => `<circle cx="${x}" cy="${y}" r="9.500" fill="${colours[i % colours.length]}"/>`);

const sticks = (colour) => repeat([[74, 0], [86, 4], [98, -3], [110, 5], [122, 1]], (x, y) =>
  `<rect x="${x - 4}" y="${88 + y}" width="8" height="48" rx="2" fill="${colour}"/>`);

const box = (fill, dark, motif) => svg(
  `<path d="M42 30l12-14h116l-12 14z" fill="${fill}" opacity=".7"/><path d="M158 30l12-14v146l-12 16z" fill="${dark}"/>
   <rect x="42" y="30" width="116" height="148" fill="${fill}"/><ellipse cx="100" cy="112" rx="44" ry="41" fill="#fff"/>${motif}`);

const cans = (fill, dark) => svg(
  `<path d="M18 76l16-18h116l-14 18z" fill="${fill}" opacity=".75"/><rect x="18" y="76" width="118" height="100" fill="${fill}"/>
   <path d="M18 128l28-18 26 18 28-18 36 20" fill="none" stroke="#fff" stroke-width="6"/>
   <rect x="128" y="92" width="48" height="86" rx="7" fill="${dark}"/><ellipse cx="152" cy="93" rx="24" ry="7" fill="#d6dde2"/>
   <path d="M128 138l16-10 14 10 18-11" fill="none" stroke="#fff" stroke-width="5"/>`);

const bottle = (fill, label, cap) => svg(
  `<rect x="85" y="12" width="30" height="18" rx="4" fill="${cap}"/>
   <path d="M88 30h24v18q28 14 28 40v80q0 12-12 12H72q-12 0-12-12V88q0-26 28-40z" fill="${fill}"/>
   <rect x="60" y="98" width="80" height="50" fill="#fff"/><circle cx="100" cy="123" r="17" fill="${label}"/>
   <rect x="68" y="80" width="6" height="88" rx="3" fill="#fff" opacity=".35"/>`);

const jar = (fill, lid) => svg(
  `<rect x="54" y="26" width="92" height="24" rx="6" fill="${lid}"/><rect x="44" y="50" width="112" height="130" rx="18" fill="${fill}"/>
   <rect x="44" y="88" width="112" height="58" fill="#fff"/><circle cx="100" cy="117" r="19" fill="${fill}"/>
   <rect x="54" y="60" width="7" height="108" rx="3" fill="#fff" opacity=".35"/>`);

const tin = (fill) => svg(
  `<rect x="42" y="38" width="116" height="138" fill="#cfd6db"/><ellipse cx="100" cy="176" rx="58" ry="8" fill="#b4bec7"/>
   <rect x="42" y="56" width="116" height="102" fill="${fill}"/><ellipse cx="100" cy="107" rx="36" ry="30" fill="#fff"/>
   ${repeat([[84, 102], [106, 95], [118, 112], [96, 117]], (x, y) => `<ellipse cx="${x}" cy="${y}" rx="11" ry="7" fill="${fill}"/>`)}
   <ellipse cx="100" cy="38" rx="58" ry="11" fill="#e6ebee" stroke="#b4bec7" stroke-width="3"/>`);

const carton = (fill) => svg(
  `<path d="M58 62l18-34h50l18 34z" fill="#eef2f4"/><rect x="74" y="16" width="54" height="14" fill="#dde4e8"/>
   <rect x="58" y="62" width="86" height="116" fill="#fff" stroke="#dde4e8" stroke-width="2"/><rect x="58" y="98" width="86" height="58" fill="${fill}"/>
   <path d="M101 108q14 18 14 27a14 14 0 0 1-28 0q0-9 14-27z" fill="#fff"/>`);

const brick = (fill, dark, wrap) => svg(
  `<path d="M22 84l28-30h130l-22 30z" fill="${fill}"/><path d="M158 84l22-30v78l-22 38z" fill="${dark}"/>
   <rect x="22" y="84" width="136" height="86" fill="${fill}"/><path d="M62 84l24-30h46l-22 30v86H62z" fill="${wrap}"/>`);

const water = () => svg(repeat([[34, 0], [78, 0], [122, 0]], (x) =>
  `<rect x="${x + 11}" y="34" width="20" height="12" rx="3" fill="#1c6fb8"/>
   <path d="M${x + 12} 46h18q12 12 12 30v92q0 8-8 8H${x + 8}q-8 0-8-8V76q0-18 12-30z" fill="#bfe3f5"/>
   <rect x="${x}" y="96" width="42" height="34" fill="#1c6fb8"/>`) +
  '<rect x="26" y="140" width="146" height="12" fill="#fff" opacity=".5"/>');

const loaf = (crust, crumb, band) => svg(
  `<path d="M22 96q-6-46 40-50h76q46 4 40 50l-4 70q0 10-10 10H36q-10 0-10-10z" fill="${crumb}" stroke="#d8c7a8" stroke-width="3"/>
   <ellipse cx="100" cy="76" rx="74" ry="28" fill="${crust}"/><rect x="25" y="118" width="150" height="30" fill="${band}"/>`);

const buns = (fill, dark, hole) => svg(repeat([[62, 88], [136, 84], [98, 138]], (x, y) =>
  `<ellipse cx="${x}" cy="${y}" rx="42" ry="33" fill="${fill}"/><path d="M${x - 24} ${y - 14}q22-14 44-3" stroke="${dark}" stroke-width="5" fill="none" stroke-linecap="round"/>
   ${hole ? `<ellipse cx="${x}" cy="${y + 2}" rx="12" ry="8" fill="${dark}"/>` : ""}`));

const baguette = () => svg(
  `<g transform="rotate(-32 100 104)"><rect x="6" y="80" width="188" height="46" rx="23" fill="#d99b4e"/>
   ${repeat([[44, 0], [78, 0], [112, 0], [146, 0]], (x) => `<path d="M${x - 8} 90l16 25" stroke="#f6dcae" stroke-width="9" stroke-linecap="round"/>`)}</g>`);

const croissants = () => svg(repeat([[82, 84], [118, 142]], (x, y) =>
  `<path d="M${x - 56} ${y + 22}q4-52 56-54 52 2 56 54-22 6-32-14-24-14-48 0-10 20-32 14z" fill="#dc9a46"/>
   <path d="M${x - 24} ${y - 22}l8 28M${x} ${y - 30}v30M${x + 24} ${y - 22}l-8 28" stroke="#b87426" stroke-width="4"/>`));

const muffins = () => svg(repeat([[62, 82], [138, 82], [100, 134]], (x, y) =>
  `<path d="M${x - 26} ${y}h52l-8 40h-36z" fill="#8aa7d6"/><ellipse cx="${x}" cy="${y}" rx="33" ry="23" fill="#dfa95d"/>
   <circle cx="${x - 12}" cy="${y - 5}" r="5" fill="#3f4f9b"/><circle cx="${x + 9}" cy="${y - 9}" r="5" fill="#3f4f9b"/><circle cx="${x + 2}" cy="${y + 7}" r="5" fill="#3f4f9b"/>`));

const rounds = (fill, light, leaf = "#4d8b31") => svg(repeat([[100, 72], [60, 130], [140, 130]], (x, y) =>
  `<circle cx="${x}" cy="${y}" r="43" fill="${fill}"/><ellipse cx="${x - 15}" cy="${y - 15}" rx="11" ry="8" fill="${light}" opacity=".7"/>
   <path d="M${x} ${y - 38}q4-15 19-13-3 14-19 13z" fill="${leaf}"/>`));

const halves = (skin, flesh, centre) => svg(
  `<ellipse cx="72" cy="112" rx="52" ry="62" fill="${skin}"/><ellipse cx="128" cy="116" rx="50" ry="60" fill="${skin}"/>
   <ellipse cx="128" cy="116" rx="41" ry="51" fill="${flesh}"/><circle cx="128" cy="126" r="19" fill="${centre}"/>`);

const roots = (fill, dark) => svg(repeat([[74, 94, -28], [126, 100, 24], [98, 142, 4]], (x, y, i) =>
  `<g transform="rotate(${[-28, 24, 4][i]} ${x} ${y})"><path d="M${x - 58} ${y}q24-36 66-28 40 6 52 28-14 26-54 28-42 2-64-28z" fill="${fill}"/>
   <path d="M${x - 20} ${y - 10}h14M${x + 8} ${y + 9}h16" stroke="${dark}" stroke-width="4" stroke-linecap="round"/></g>`));

const stalks = (fill, tip) => svg(repeat([[56, 0], [78, 0], [100, 0], [122, 0], [144, 0]], (x, y, i) =>
  `<rect x="${x - 8}" y="${36 + (i % 2) * 10}" width="16" height="138" rx="8" fill="${fill}"/>
   <path d="M${x} ${16 + (i % 2) * 10}q13 20 8 42h-16q-5-22 8-42z" fill="${tip}"/>`) +
  '<rect x="42" y="112" width="116" height="16" rx="4" fill="#7a5bb0"/>');

const leafy = (fill, dark, light) => svg(
  `<path d="M100 18q34-6 46 22 34 14 26 50 8 40-24 58-20 32-48 30-28 2-48-30-32-18-24-58-8-36 26-50 12-28 46-22z" fill="${dark}"/>
   <path d="M100 42q26-2 34 24 24 18 14 46-4 40-48 58-44-18-48-58-10-28 14-46 8-26 34-24z" fill="${fill}"/>
   <path d="M100 58v108M100 92l-28-20M100 92l28-20M100 124l-32-22M100 124l32-22" stroke="${light}" stroke-width="6" fill="none" stroke-linecap="round"/>`);

const peppers = (fill, dark) => svg(repeat([[64, 0], [136, 14]], (x, y) =>
  `<path d="M${x} ${56 + y}q-46-12-46 38 0 60 30 66 16 6 32 0 30-6 30-66 0-50-46-38z" fill="${fill}"/>
   <path d="M${x} ${60 + y}q-10 44 0 98" stroke="${dark}" stroke-width="5" fill="none"/><path d="M${x} ${58 + y}q-2-20 8-28" stroke="#3d6b28" stroke-width="9" fill="none" stroke-linecap="round"/>`));

const melon = () => svg(
  `<path d="M14 82a86 86 0 0 0 172 0z" fill="#2f7a35"/><path d="M24 82a76 76 0 0 0 152 0z" fill="#e7f3cf"/><path d="M33 82a67 67 0 0 0 134 0z" fill="#e8474c"/>
   ${repeat([[70, 100], [100, 118], [130, 100], [100, 96]], (x, y) => `<ellipse cx="${x}" cy="${y}" rx="4" ry="6" fill="#7c1f24" opacity=".6"/>`)}`);

const bunch = (fill, dark) => svg(repeat(
  [[64, 66], [100, 62], [136, 66], [82, 94], [118, 94], [100, 122], [68, 114], [132, 114], [100, 150]], (x, y) =>
  `<circle cx="${x}" cy="${y}" r="20" fill="${fill}" stroke="${dark}" stroke-width="2"/><circle cx="${x - 6}" cy="${y - 6}" r="5" fill="#fff" opacity=".5"/>`) +
  '<path d="M100 44V18" stroke="#7a5a34" stroke-width="8" stroke-linecap="round"/>');

const punnet = (fill, dark) => svg(repeat(
  [[56, 74], [84, 66], [114, 66], [144, 74], [70, 92], [100, 88], [130, 92]], (x, y) =>
  `<circle cx="${x}" cy="${y}" r="19" fill="${fill}"/><circle cx="${x}" cy="${y - 4}" r="6" fill="${dark}"/>`) +
  '<path d="M26 96h148l-12 80H38z" fill="#e4f1ea" stroke="#a9c9b8" stroke-width="3"/><path d="M46 112h108M50 132h100M53 152h94" stroke="#a9c9b8" stroke-width="3"/>');

const pie = (crust, top, motif) => svg(
  `<circle cx="100" cy="102" r="78" fill="${crust}"/><circle cx="100" cy="102" r="63" fill="${top}"/>${motif}`);

const bird = () => tray(
  `<ellipse cx="100" cy="116" rx="54" ry="39" fill="#f0bf8f"/><ellipse cx="58" cy="136" rx="22" ry="15" fill="#e5ab77"/>
   <ellipse cx="142" cy="136" rx="22" ry="15" fill="#e5ab77"/><ellipse cx="84" cy="98" rx="18" ry="9" fill="#fff" opacity=".4"/>`);

const bag = () => svg(
  `<path d="M38 62h124l12 116H26z" fill="#a8b9a0"/><path d="M68 78V50a32 32 0 0 1 64 0v28" fill="none" stroke="#173c32" stroke-width="8" stroke-linecap="round"/>
   <circle cx="100" cy="122" r="22" fill="#c8f169"/>`);

const pepperoni = repeat([[78, 82], [120, 78], [100, 112], [72, 124], [130, 122]], (x, y) =>
  `<circle cx="${x}" cy="${y}" r="11" fill="#b8322a"/>`);
const slits = '<path d="M100 66v26M100 112v26M64 102h26M110 102h26" stroke="#a86d2c" stroke-width="7" stroke-linecap="round"/>';

// First match wins, so precise names come before general ones.
const DRAWINGS = [
  [/tourtiere/, () => pie("#c98a3e", "#e3b062", slits)],
  [/pizza/, () => pie("#d99b4e", "#f3c64d", pepperoni)],
  [/croquette|batonnet/, () => sack("#0aa4d6", "#0a7fa8", dots(["#e0a04c", "#cf8b36"]), true)],
  [/crevette/, shrimp],
  [/saumon/, () => fish("#f58d62", "#ffd2bd")],
  [/truite/, () => fish("#f2a184", "#ffe0d2")],
  [/tilapia|goberge/, () => fish("#f3e7dc", "#d9c3b2")],
  [/aile|pilon|haut.* de cuisse|cuisse/, () => wings("#eeb084", "#d38f60")],
  [/(poulet|dinde).*(entier|grain)|entier.*(poulet|dinde)/, bird],
  [/poulet|dinde/, () => cuts("#f5b7a4", "#e3917a")],
  [/bacon/, () => strips("#c4473f", "#f6cfc4")],
  [/saucisse/, () => strips("#b5654a", "#cf8569")],
  [/jambon/, () => cuts("#f3a6a6", "#dd8080")],
  [/boeuf|bifteck/, () => cuts("#b22d38", "#efd9cf")],
  [/porc/, () => cuts("#ee9f92", "#f8ded5")],
  [/beurre d.arachide/, () => jar("#b8773a", "#c0392b")],
  [/beurre|mozzarella/, () => brick("#f8e7a6", "#e4cd7c", "#fff8dc")],
  [/fromage/, () => brick("#f5a83a", "#da8a1c", "#fbd08d")],
  [/lait/, () => carton("#2d6fb3")],
  [/oeuf/, () => svg(repeat([[62, 118], [100, 104], [138, 118]], (x, y) =>
    `<ellipse cx="${x}" cy="${y}" rx="29" ry="38" fill="#f6e3cc" stroke="#e2c6a3" stroke-width="3"/>`))],
  [/baguette/, baguette],
  [/croissant/, croissants],
  [/muffin/, muffins],
  [/bagel/, () => buns("#d99b4e", "#a86d2c", true)],
  [/hot.?dog/, () => buns("#e2ab62", "#f6d9a6", false)],
  [/pain de ble/, () => loaf("#96602c", "#c99a63", "#173c32")],
  [/pain/, () => loaf("#c98a3e", "#f1dcb5", "#c0392b")],
  [/frites/, () => sack("#d63a2f", "#a5241b", sticks("#f3c64d"), true)],
  [/melange de legumes/, () => sack("#2e7d32", "#1f5c23", dots(["#f08a24", "#6fae3c", "#f3c64d"]), true)],
  [/mais.*grain|grain.*mais/, () => sack("#2e7d32", "#1f5c23", dots(["#f3c64d", "#e8b32e"]), true)],
  [/pois/, () => sack("#2e7d32", "#1f5c23", dots(["#6fae3c", "#4d8b31"]), true)],
  [/croustille/, () => sack("#f0b429", "#c98f12", dots(["#f3d27a", "#e6b84f"]))],
  [/cafe/, () => sack("#4b2f22", "#33201a", dots(["#6b4230", "#4b2f22"]))],
  [/farine/, () => sack("#e9dcc0", "#cbb68b", dots(["#e9dcc0", "#dccba5"]))],
  [/riz/, () => sack("#7a2333", "#5a1724", dots(["#f4efe2", "#e6dcc4"]))],
  [/avoine/, () => box("#8a5a2f", "#6a421f", dots(["#ead2a4", "#d8b97f"]))],
  [/cereale.*son|son.*raisin/, () => box("#7d4f9e", "#5f3a7c", dots(["#b98045", "#b98045", "#4f2f5f"]))],
  [/cereale/, () => box("#e3622b", "#b84818", dots(["#f3c64d", "#eab13a"]))],
  [/spaghetti/, () => box("#c62828", "#8e1b1b", sticks("#f0cf7a"))],
  [/macaroni|penne/, () => box("#c62828", "#8e1b1b", dots(["#f0cf7a", "#e2b95a"]))],
  [/sauce/, () => jar("#cf3a2b", "#2e7d32")],
  [/haricots rouges/, () => tin("#a83232")],
  [/huile/, () => bottle("#a8b23c", "#6d7a1c", "#33401a")],
  [/jus de pomme/, () => bottle("#e0a83a", "#c62828", "#c62828")],
  [/jus/, () => bottle("#ffa726", "#ff8f00", "#2e7d32")],
  [/eau de source/, water],
  [/citron/, () => cans("#6fae3c", "#4d8b31")],
  [/boisson gazeuse/, () => cans("#b3151d", "#8e0f16")],
  [/avocat/, () => halves("#33501f", "#dbe58a", "#7c4e24")],
  [/kiwi/, () => halves("#7a5a34", "#9ccc3c", "#f1f5d0")],
  [/melon/, melon],
  [/raisins verts/, () => bunch("#b5d35c", "#8bb032")],
  [/raisins/, () => bunch("#7b2348", "#571632")],
  [/bleuet/, () => punnet("#4d63b0", "#2f3f80")],
  [/fraise/, () => punnet("#e23b3b", "#b32222")],
  [/pamplemousse/, () => rounds("#f49a6c", "#ffd9c4")],
  [/orange|clementine/, () => rounds("#fb8c00", "#ffd08a")],
  [/tomate/, () => rounds("#e03a2f", "#ff9d8f")],
  [/pomme(?!.*de terre)/, () => rounds("#d9363b", "#ffb1a8")],
  [/patate|pommes de terre/, () => roots("#d99a5b", "#b57639")],
  [/navet/, () => rounds("#e9dff0", "#fff")],
  [/oignons rouges/, () => rounds("#93345f", "#d79ab8", "#c9a86b")],
  [/oignon/, () => rounds("#dba24a", "#f7dca6", "#b98a3c")],
  [/carotte/, () => stalks("#f57c00", "#4d8b31")],
  [/asperge/, () => stalks("#6fae3c", "#4d8b31")],
  [/haricots verts|celeri|concombre/, () => stalks("#8cc152", "#5f9a2e")],
  [/laitue|chou|brocoli|mesclun/, () => leafy("#9ccc55", "#5f9a2e", "#dff0b8")],
  [/poivrons verts/, () => peppers("#4d9a35", "#357324")],
  [/poivron/, () => peppers("#d9302c", "#a81f1c")],
];

export function drawing(name) {
  const plain = name.toLowerCase().replaceAll("œ", "oe")
    .normalize("NFD").replace(/[\u0300-\u036f]/g, "");
  const found = DRAWINGS.find(([pattern]) => pattern.test(plain));
  return found ? found[1]() : bag();
}
