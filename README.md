![PanierPilot, an experiment by Save Point. Is the agent the goal? The best answer, by the simplest path that can reach it.](assets/readme/hero.svg)

# PanierPilot

> **This project is a test, not a product.** We built an agent to understand
> something simple: many problems do not need one.

PanierPilot is a grocery assistant. You write your list, and it
finds the cheapest basket within your budget and the number of stores you accept
to visit. The stores, flyers and prices are synthetic.

[The story](#the-story) ·
[Do you need an agent?](#do-you-need-an-agent) ·
[Install](#install) ·
[Use the app](#use-the-app) ·
[How it works](#how-the-agent-works) ·
[The math](#the-math-behind-the-basket) ·
[Known limits](#known-limits)

## The story

A shopper walks into a market with a short list: milk, bread, eggs. And one
wish: *not too expensive, and not too far.*

Two helpers are waiting at the door.

The first one is a wonderful talker. It understands half-finished sentences,
changes of mind, even silences. Ask for a price, though, and it will give you one
with a smile, whether it knows it or not.

The second one hardly speaks. It understands only numbers. But when it says
"nothing cheaper exists", it has proved it.

"Which one should I trust?" asks the shopper.

"Let the first one listen, and the second one count," says the old grocer.

The shopper is delighted, and turns to leave with both of them. The grocer adds:

"But if you had simply ticked three boxes on a sheet of paper, would you have
needed the talker at all?"

### Is the agent the goal?

No. Nobody wakes up wanting an agent. The shopper wants milk, bread and eggs at a
fair price. The agent is one road to that, and a road is not a destination.

It is easy to forget. We discover a powerful tool, and suddenly every problem
seems to be waiting for it. We stop asking *"what does this person need?"* and
start asking *"where can I put my agent?"* The question has turned around, and we
did not notice.

### Then should we always choose the simple way?

Always **start** there. Simple does not mean poor: it means that every part has a
reason to exist. Complexity is a price, and someone pays it every day in money,
in waiting, in maintenance and in new ways to fail. It must buy something in
return.

So add the talker when people really need to talk. Not before.

### What matters, then?

That the request gets the right answer: the best one, when "best" can be proved.
The shopper will never ask how many models worked on the basket. They will look at
the total.

> **The best answer, by the simplest path that can reach it.**

## Do you need an agent?

We took our own agent apart and asked each step whether it needed a language
model.

![Which steps really need AI? Understanding a free sentence: yes. Telling milk from chocolate milk: for now, a well-labelled catalogue could do it. Remembering the basket, choosing the next step, finding the cheapest basket, and writing prices and totals: no.](assets/readme/ai-or-code.svg)

One clear yes in six. The rest is ordinary code, and it is the ordinary code that
makes the answer trustworthy.

For this problem, a form with a list, a budget and a number of stores, connected
to the same solver, would give most of the value. The agent adds comfort: free
sentences, changes of mind, and an explanation when no basket is possible. That
may be worth its cost, or not. It should be a decision, not a reflex.

Before building one, ask three questions:

1. **Is the input really open?** If a form can capture it, build the form.
2. **Can the answer be checked?** If not, a confident mistake will go unnoticed.
3. **Is the value greater than the cost** of running, testing and maintaining it?

One "no" is enough to start with something simpler.

## Install

You need Python 3.10 or newer and a [Vercel AI Gateway](https://vercel.com/ai-gateway)
key, which the app uses to call Claude. Run every command from the root of the
repository.

**1. Create and activate a virtual environment**

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**2. Install the libraries**

They are listed in `pyproject.toml`. Upgrade pip first: old versions cannot do
this kind of install.

```
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

`[dev]` adds the test tools. For the notebooks, use `".[dev,experiments]"`.

**3. Add your key**

Create a file named `.env` at the root of the repository. Git ignores it.

```
AI_GATEWAY_API_KEY=your_key_here
```

**4. Register the prompts**

The app reads its prompts from a local MLflow database, `mlflow.db`, which is
not in Git. Create it once, and again whenever a prompt file is added:

```
python -m training.experiments.register_prompt
```

**5. Check the installation**

```
python -m pytest -q
```

The tests make no paid model calls. A few are skipped in a fresh clone, because
they need the flyer images, which are not in Git.

## Use the app

### In the browser

```
python -m src.alpha.api
```

Then open http://127.0.0.1:8000. Without the flyer images, the app works but
does not show the original flyer pages.

### In the terminal

```
python -m src.alpha.cli
```

### What to write

Write in French Or English, one message after another. Each message changes the same
basket:

| You write | What happens |
|---|---|
| « Je veux du lait et du pain pour 20 $ » | Two products, 20 $ budget |
| « Ajoute 1 kg de poulet » | Adds chicken, keeps the rest |
| « Finalement, un seul magasin » | Same basket, one store at most |
| « Égalise les prix chez ÉcoMax » | Turns on price matching |
| « Retiens que je visite un seul magasin » | Saved for future conversations |

By default the agent visits at most two stores.

Terminal commands: `/help`, `/panier` (show the basket), `/memoire` (show limits
and saved preferences), `/reset` (new conversation), `/forget` (erase saved
preferences), `/debug` (show each step) and `/exit`.

## How the agent works

**Claude understands the language. Python makes the decisions.** Claude never
chooses an offer, calculates a total or states a price.

The agent is a [LangGraph](https://langchain-ai.github.io/langgraph/) graph of
six steps. Plain `if` statements choose the next step, not the model.

![What happens when a request arrives. 1, Claude understands the sentence. 2, Python updates the basket. 3, Python searches for offers in five stores. 4, Claude filters out the wrong products. 5, OR-Tools proves the cheapest basket. 6, Python writes the answer. A simple question goes from step 1 straight to step 6 and does not touch the basket.](assets/readme/request-flow.svg)

If something goes wrong on the way (an unclear request, nothing found, a model
failure), the agent goes directly to step 6 and says so.

### 1. Understand the request

Claude receives the message, the current basket, the last six messages and any
question the agent is waiting on. It returns a structured object checked by
Pydantic. For « Je veux du lait et du pain pour 20 $ »:

```json
{
  "kind": "update_basket",
  "add": [{"name": "lait"}, {"name": "pain"}],
  "budget_dollars": 20
}
```

It returns only the **changes**, never a whole new basket. A limit you do not
mention again cannot be lost, because nothing touches it.

### 2. Update the basket

Python applies the changes to the saved basket. A message is applied completely
or not at all: if something is unclear, the basket stays as it was and the agent
asks a question.

The state is saved after each step under a conversation identifier
(`thread_id`), so the next message continues from the same basket. A general
question goes directly to the answer and leaves the basket alone.

| Memory | Contents | Lifetime |
|---|---|---|
| Conversation | Messages, basket, offers, last result | In RAM: lost when the program stops |
| Preferences | Store limit, usual brands and sizes | Saved in `runtime/preferences.json` |

### 3. Find the offers

1. **Search.** A lexical search with a French lexicon (« patates »,
   « liqueur », « gruau ») finds every plausible offer. It is deliberately
   generous: « lait » also finds chocolate milk.
2. **Filter.** Claude checks what each candidate really is and removes the wrong
   ones.

Products already checked are reused, so changing only the budget costs no new
filter call.

### 4. Hand over to OR-Tools

The optimizer receives validated data only, no text to interpret:

- the accepted offers for each product, with prices in cents;
- the budget, if there is one;
- the maximum number of stores;
- whether price matching is on.

If a product has no offer, or is sold by weight and no weight was given, the
agent calculates a partial basket for the others and asks about it. If no basket
fits the limits, it solves again with one limit changed, to say what would work:
the lowest possible cost, or the number of stores needed. It never changes your
limits by itself.

## The math behind the basket

Choosing the cheapest offer for each product is easy, until the number of stores
is limited. The choices then depend on each other: a cheap offer is only useful
if its store is worth visiting. This is an integer optimization problem, solved
with [OR-Tools CP-SAT](https://developers.google.com/optimization/cp/cp_solver).

### Decisions

| Symbol | Meaning |
|---|---|
| `x[p,o]` | 1 if offer `o` is bought for product `p`, otherwise 0 |
| `y[s]` | 1 if store `s` is visited, otherwise 0 |
| `c[p,o]` | Price of that offer, in cents |
| `K` | Maximum number of stores |
| `B` | Budget in cents, if given |

### Objective

Pay as little as possible:

```math
\min \sum_{p} \sum_{o} c_{p,o} \, x_{p,o}
```

### Constraints

Buy exactly one offer for each product. With "at most one", the cheapest answer
would be to buy nothing:

```math
\sum_{o} x_{p,o} = 1 \qquad \text{for each product } p
```

Buying an offer means visiting its store:

```math
x_{p,o} \le y_{s} \qquad \text{for each offer } o \text{ sold in store } s
```

A store where nothing is bought does not count as visited:

```math
y_{s} \le \sum_{(p,o) \text{ in store } s} x_{p,o}
```

Respect the store limit and the budget:

```math
\sum_{s} y_{s} \le K \qquad\qquad \sum_{p} \sum_{o} c_{p,o} \, x_{p,o} \le B
```

### Example

Three products, with the regular prices of three of the five stores:

| | ÉcoMax | FamiliPrix | Rabais Plus |
|---|---|---|---|
| Milk 2 %, 2 L | 4.99 | 5.09 | **4.69** |
| White bread, 675 g | 3.29 | **2.27** | 3.19 |
| Large eggs, 12 | **3.39** | 4.09 | 3.99 |

![The cheapest basket for each store limit. 1 store: everything at FamiliPrix, 11.45 $. 2 stores: milk and eggs at ÉcoMax, bread at FamiliPrix, 10.65 $. 3 stores: milk at Rabais Plus, bread at FamiliPrix, eggs at ÉcoMax, 10.35 $.](assets/readme/best-baskets.svg)

With two stores, milk is no longer bought where it is cheapest: a third trip
would save only 0.30 $. With a budget of 10 $ and two stores, no basket exists,
and the agent says so. The other two stores do not improve any of these totals.

### Details that matter

- **Prices are whole cents.** CP-SAT works with integers, and this avoids
  rounding errors.
- **Products sold by weight.** The price is estimated from the requested weight:
  `price per lb / 453.59237 × grams`.
- **Amounts are preferences.** The optimizer first keeps offers with at least
  90 % of the requested amount. If no basket is possible, it tries again with
  every offer and tells you.
- **Price matching.** When it is on, ÉcoMax can sell the identical item (same
  brand, name and size) at a competitor's lower price. A second solve then keeps
  the lowest total and minimizes the number of stores. This is a rule of the
  demo, not a real store policy.
- **Proof.** An `OPTIMAL` status means that no cheaper basket respects the
  limits, given the offers received. The solver has 10 seconds; if it runs out of
  time, the basket is not called the cheapest.

The code is in `src/alpha/tools/optimizer.py`, and the notebook
`training/experiments/07_optimize_basket.ipynb` builds the model step by step.

## See how it behaves

Every turn is recorded in the local `mlflow.db`: message, reply, steps and
automatic checks. Rate a reply with the thumbs in the web app, or with `/bien`
and `/mauvais [commentaire]` in the terminal.

```
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
python -m training.experiments.review_turns
```

The first opens the traces (experiment `alpha-agent`). The second lists the
turns with a failed check, a thumbs down or a triggered guardrail, to turn into
test cases.

**Messages are stored as typed, on this computer only.** Do not type
passwords or personal information. The name entered in the web app is not
recorded.

## Use the search from Python

| Part | Selected configuration |
|---|---|
| Catalogue | JSON files in `Project_Alpha_Products_V3/` |
| Retriever | R2, lexical search with a French lexicon |
| Model | Claude Haiku 5.5 (`anthropic/claude-haiku-5.5`) |
| Prompt | `prompts:/alpha-semantic-relevance/2`, from the MLflow Prompt Registry |

Run from the repository root:

```python
from src.alpha.schemas import BasketRequest, ProductRequest
from src.alpha.tools.pipeline import build_default_pipeline

pipeline = build_default_pipeline()

basket = BasketRequest(
    products=[ProductRequest(name="gruau"), ProductRequest(name="poisson")]
)

for result in pipeline.run_basket(basket):
    if result.succeeded:
        for offer in result.offers:
            print(offer.offer_id, offer.store.value, offer.product.name,
                  offer.product.brand, offer.product.unit, offer.product.price)
    else:
        print(result.request.name, result.status.value,
              result.semantic_outcome.value, result.semantic_error)
```

There is one result per requested product, in request order. If the model
fails, `offers` is empty and `semantic_failed` is true: that is not the same
as "nothing relevant exists". `succeeded` with no offers means the model
rejected every candidate.

## Known limits

- **Synthetic data.** Stores, prices and flyers are invented, so the savings are
  not real savings.
- **One person, one computer.** There are no accounts, and saved preferences are
  shared by every conversation.
- **Conversations are not saved.** Restarting the app empties the basket.
- **One offer per product.** You cannot ask for three cartons of milk.
- **No choice of store.** You can limit how many stores to visit, but not ask for
  or exclude a specific one.
- **Validation is pending.** The scores so far were measured on
  the 93 pairs used during development. The 40-case held-out set has not been
  reviewed by a French speaker or scored, so Prompt V2 is a provisional
  choice, pinned by version and without an alias.
- **Notebook 01.** Do not re-run it on an existing `mlflow.db`: it can add extra
  prompt versions. `register_prompt` is safe to run again.
