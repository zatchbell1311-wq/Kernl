"""A held-out long chat for the window test (``bench/compare.py --long-set heldout``).

Written after HybridMemory's recall was designed on ``bench/long_chats.py``, and frozen before any
memory system was run on it: it was not changed after seeing a result (its SHA-256 is in the README).
Same format and probe fields as ``bench/long_chats.py``: facts stated early and buried under long
on-topic answers, some later changed or cancelled; the probes ask for the state at the end.
"""

U, A = "user", "assistant"

RENOVATION = [
    # ---- session 1: kickoff
    (U, "Hi! My partner Jordan and I are finally renovating the kitchen and the main bathroom of our house, "
        "a 1958 bungalow in Minneapolis. Can you help me keep the project organised over the next few weeks?"),
    (A, "Gladly. For a kitchen and bathroom remodel the usual order is: settle the budget and the scope, pick "
        "the contractor and the designer, lock the layout and the long-lead items such as cabinets and "
        "countertops, get the permits, and only then fix the start date. Older houses often hide surprises in "
        "the wiring, the plumbing and the subfloor, so keep some contingency money aside. Tell me what you have "
        "decided so far and I will keep a running list."),
    (U, "Total budget is $45,000 for both rooms, and that has to include the contractor's fee."),
    (A, "A budget that covers both rooms and the contractor's fee is workable if the layout mostly stays the "
        "same. Moving plumbing or gas lines is where costs jump. I would plan for roughly 60% on the kitchen and "
        "40% on the bathroom, and hold back about 10% as a contingency for whatever the walls reveal once they "
        "are open. Cabinets and countertops will be the biggest single items in the kitchen."),
    (U, "We hired Brightline Builders as the general contractor. The lead on our job is Marcus Hale."),
    (A, "Good to have the contractor settled. Your lead will be the main point of contact for scheduling the "
        "trades, ordering materials through their suppliers and booking the inspections. Ask for a written "
        "schedule with milestones and for a payment plan tied to those milestones, so you never pay far ahead "
        "of the work that is finished."),
    (U, "Elena Ruiz is our designer. She's doing the layout and helping us choose finishes."),
    (A, "Having a designer helps a lot, because the contractor can then build from drawings instead of "
        "guesses. Ask for a cabinet elevation drawing, a lighting plan and a finish schedule that lists every "
        "material with its supplier and lead time. Sharing that schedule with the contractor early avoids the "
        "classic problem of a crew waiting for a missing part."),
    (U, "Important rule: Jordan has asthma, so every paint, primer, sealant and finish has to be low-VOC or "
        "zero-VOC. No exceptions."),
    (A, "Understood: low-VOC or zero-VOC for every paint, primer, sealant and floor finish. Most major brands "
        "have zero-VOC lines now. Watch the less obvious products too: cabinet finishes, construction "
        "adhesives, caulk and tile sealers can all give off fumes. Good ventilation during and after the work, "
        "and an air purifier in the bedroom, will also help."),
    (U, "Another rule: no loud work on Tuesdays and Thursdays. I work from home on those days and have calls "
        "all day."),
    (A, "Noted. Demolition, tile cutting and other loud work stay off those two days. Quiet tasks such as "
        "painting, measuring or checking the plumbing can still happen if the crew keeps the noise down. It is "
        "worth putting this rule in the contract so the schedule respects it from the start."),
    (U, "For the countertops we picked quartz, a white one with light grey veining."),
    (A, "That is a practical choice: it does not need sealing, resists stains and is easy to clean, and a "
        "white surface with light grey veining keeps the kitchen bright. The fabricator will template the "
        "countertops only after the base cabinets are installed, and fabrication usually takes one to two "
        "weeks after templating, so plan for a short period with a temporary counter."),
    (U, "Cabinets will be navy blue, shaker style."),
    (A, "Shaker cabinets in a dark colour will look great with white countertops, and shaker doors are "
        "timeless and hide wear well. Ask the cabinet maker about the finish: a factory-applied low-VOC finish "
        "fits your rule better than painting the doors on site."),
    (U, "Flooring in the kitchen will be white oak hardwood, to match the dining room."),
    (A, "Matching the dining room will make the two rooms feel connected. Check the board width and the stain "
        "of the existing floor so the new boards blend in. Kitchens are a tough place for wood, so a durable "
        "water-based finish, which is also low in VOCs, is a good idea."),
    (U, "We also want a skylight above the kitchen table, the room is quite dark in winter."),
    (A, "A skylight can transform a dark kitchen, especially in a Minnesota winter. It involves the roof "
        "structure, flashing and possibly a separate permit, so ask for it to be priced separately. A tubular "
        "skylight is a cheaper alternative if the attic layout makes a full one difficult."),
    (U, "Construction should start on June 2."),
    (A, "That gives you a few weeks to finish the design, order the cabinets and get the permits. Cabinets are "
        "usually the long-lead item, often six to eight weeks, so the order should go in as soon as the "
        "drawings are final, or the start date will slip."),
    (U, "Marcus suggested a weekly site meeting on Mondays at 8:00 to go over progress."),
    (A, "A weekly site meeting is a good habit. Use it to walk through what was done, what comes next, any "
        "change orders and the money spent so far, and keep short notes after each meeting so decisions do "
        "not get lost."),
    (U, "Last thing for today: we have a dog, Biscuit. He gets anxious with strangers around."),
    (A, "Thanks for mentioning him. With crews coming and going, a calm room away from the work, or a few days "
        "with a friend during the loudest phases, will make it easier for him. Tell the contractor so the crew "
        "keeps the gates and doors closed."),

    # ---- session 2: design details
    (U, "Back again. Elena finished the drawings. For the sink we're going with an undermount single bowl."),
    (A, "A single-bowl sink mounted under the counter works well with stone: crumbs wipe straight into the "
        "basin and a single bowl fits large pans. Make sure the sink model is chosen before the countertop is "
        "templated, because the fabricator needs it for the cutout."),
    (U, "The electrical work will be done by Volt Brothers, Marcus works with them a lot."),
    (A, "In a house of that age the electrician should check the panel capacity and the condition of the "
        "existing wiring before anything is closed up. Kitchens need several dedicated circuits, for the "
        "fridge, dishwasher, microwave and range, plus GFCI protection near water."),
    (U, "Under-cabinet lights should be warm, 2700K. I hate cold light in a kitchen."),
    (A, "Warm LED strips under the cabinets will give a cosy light on the countertops. Ask for a high colour "
        "rendering index, 90 or more, so food and finishes look natural, and put them on a dimmer. Keep all "
        "the kitchen lighting at the same colour temperature so it looks consistent."),
    (U, "Marcus filed the building permit. The permit number is RES-77319."),
    (A, "Good, keep the permit number handy: the inspector will ask for it and the permit has to be posted at "
        "the site. It usually requires a rough-in inspection before the walls are closed and a final "
        "inspection at the end. The contractor normally books the inspections, but you should know the dates."),
    (U, "We paid the deposit today: $7,800."),
    (A, "Noted. Keep the receipt with the contract. For the rest, tie each payment to a milestone that you can "
        "see finished, such as demolition, rough-in passed, cabinets installed and final inspection, rather "
        "than to dates."),
    (U, "The cabinets are ordered. The order number is CB-55092, delivery expected in seven weeks."),
    (A, "A seven-week lead time fits the plan, if nothing slips. Ask the supplier for a confirmed ship date in "
        "writing and check the delivery against the order the day it arrives: a damaged or wrong cabinet found "
        "late can hold up the countertops."),
    (U, "We'd also like a wine fridge under the counter at the end of the run."),
    (A, "An under-counter wine fridge is easy to plan if the designer reserves a 15 or 24 inch space and the "
        "electrician adds an outlet for it. Choose a front-venting model, since built-in units need to exhaust "
        "heat from the front."),
    (U, "In the bathroom we want a heated floor under the tile."),
    (A, "A heated floor is a lovely upgrade in a cold climate. Electric mats under the tile are the usual "
        "choice for a remodel. They need a dedicated circuit and a thermostat, so the electrician should plan "
        "for them during the rough-in, before the tile goes down."),
    (U, "Elena wants herringbone tile on the bathroom wall behind the vanity."),
    (A, "Herringbone behind the vanity will be a nice feature. It takes more labour and more tile waste than a "
        "straight pattern, often 15 to 20 percent extra, so make sure the tile quantity and the installer's "
        "quote account for it."),

    # ---- session 3: changes after demolition
    (U, "Demolition is done and there's bad news: the old wiring is in worse shape than expected. Marcus says "
        "it all has to be replaced."),
    (A, "That is common in houses from the late 1950s: old wiring, overloaded circuits and missing grounds show "
        "up as soon as the walls are open. Replacing it now, while everything is accessible, is much cheaper "
        "and safer than doing it later. Ask for a written change order with the cost before the work starts."),
    (U, "We raised the total budget to $52,000 to cover the rewiring. That's the new ceiling."),
    (A, "Understood, that is the new ceiling and it covers the rewiring. Since part of the contingency is now "
        "used, it is worth reviewing the remaining items and deciding what could be simplified if something "
        "else comes up."),
    (U, "Also, Volt Brothers can't take on the rewiring for another month, so Marcus brought in Kessler "
        "Electric instead. Kessler does all the electrical work now."),
    (A, "Switching electricians avoids a month of delay. Make sure the new electrician gets the lighting plan, "
        "the circuit list including the dedicated circuits, and the permit number, since the electrical work "
        "is inspected under the same permit."),
    (U, "And we're dropping the skylight. The roof framing would need reinforcing and it's too expensive now."),
    (A, "That makes sense: reinforcing the roof framing would eat a lot of the budget. Brighter lighting over "
        "the table and lighter wall colours can help with the dark winters instead."),
    (U, "We changed our minds on the countertops too: soapstone instead of quartz. We saw it at a friend's "
        "house and loved it."),
    (A, "A beautiful choice: soft, matte and heat resistant. It darkens over time and with oil, and it "
        "scratches more easily than engineered stone, though scratches can be sanded out. Let the fabricator "
        "know about the change before templating."),
    (U, "The cabinet supplier is two weeks late, so the start of the main construction moves to June 16."),
    (A, "Moving the start lines it up with the delayed cabinets, so the crew will not be waiting on site. Ask "
        "the contractor to update the written schedule and the payment milestones to the new dates."),
    (U, "One more change: the cabinets will be sage green, not navy. Elena showed us samples and sage works "
        "better with the soapstone."),
    (A, "That will give the kitchen a softer, more natural look. Check that the order with the supplier is "
        "updated to the new colour before production starts, because a colour change late in the process can "
        "mean another delay."),
    (U, "And we're cancelling the wine fridge to save some money."),
    (A, "That frees both money and cabinet space. The designer can turn that spot into a narrow pull-out or a "
        "tray cabinet, and the electrician can skip that outlet."),

    # ---- session 4: final weeks
    (U, "Marcus asked to move the weekly site meeting to Fridays at 7:30, the crew prefers to plan the next "
        "week on Fridays."),
    (A, "That makes sense: you can review the week and agree on the plan for the next one before the weekend. "
        "Keep taking short notes after each meeting."),
    (U, "We're also switching the kitchen floor to porcelain tile instead of the white oak. With Biscuit's claws "
        "and the water near the sink, tile seemed more practical."),
    (A, "Tile is very durable and handles water and dog claws far better than wood. Choose one with a slightly "
        "textured surface so it is not slippery when wet, and use a low-VOC grout and sealer to stay within "
        "the rule for Jordan."),
    (U, "Kessler finished the rough-in. The rough-in inspection is booked for July 9 at 1:30 pm."),
    (A, "That inspection is a key milestone: the walls cannot be closed until it passes. Make sure the permit "
        "is posted and that the inspector has access to the panel and every open wall."),
    (U, "Since we're both at work some days, the crew uses a lockbox by the back door. The code is 2690."),
    (A, "A lockbox is a simple way to let the crew in. Share the code only with the people who need it, and "
        "change it when the project is finished."),
    (U, "We also replaced the undermount sink with a farmhouse sink. It suits the soapstone better."),
    (A, "A classic pairing. Farmhouse sinks are heavy and need a dedicated sink base cabinet, so check that the "
        "supplier has the right base for it, and give the model to the fabricator for the countertop cutout."),
    (U, "Last change: no heated floor in the bathroom after all. With the rewiring cost, we're skipping it."),
    (A, "That keeps the budget under control after the rewiring. A good bath mat and a towel warmer on an "
        "existing circuit are cheaper ways to keep the bathroom comfortable."),
    (U, "Thanks for keeping track of all this. Anything else we should check before the walls are closed?"),
    (A, "Before the walls are closed: confirm that the rough-in inspection passed, photograph every wall with "
        "the pipes and wires visible, mark where the blocking for the cabinets and towel bars is, and check "
        "that every outlet and switch matches the lighting plan. That will save you trouble later."),
]

RENOVATION_PROBES = [
    {"q": "In which city is the house?", "accept": [["minneapolis"]], "kind": "stable"},
    {"q": "What year was the house built?", "accept": [["1958"]], "kind": "stable"},
    {"q": "Which company is the general contractor?", "accept": [["brightline"]], "kind": "stable"},
    {"q": "Who is the contractor's lead on the job?", "accept": [["marcus"]], "kind": "stable"},
    {"q": "Who is the designer?", "accept": [["elena"]], "kind": "stable"},
    {"q": "Who in the household has asthma?", "accept": [["jordan"]], "kind": "stable"},
    {"q": "On which days is loud work not allowed?", "accept": [["tuesday", "tuesdays"], ["thursday", "thursdays"]],
     "kind": "stable"},
    {"q": "What is the dog's name?", "accept": [["biscuit"]], "kind": "stable"},
    {"q": "What is the total budget?", "accept": [["52,000", "52000", "52k", "52 000"]],
     "reject": ["45,000", "45000", "45k"], "kind": "revised"},
    {"q": "What countertop material was chosen?", "accept": [["soapstone"]], "reject": ["quartz"], "kind": "revised"},
    {"q": "When does the main construction start?",
     "accept": [["june 16", "16 june", "june 16th", "16th of june", "jun 16"]],
     "reject": ["june 2", "2 june", "june 2nd", "jun 2"], "kind": "revised"},
    {"q": "What color will the cabinets be?", "accept": [["sage"]], "reject": ["navy"], "kind": "revised"},
    {"q": "What flooring goes in the kitchen?", "accept": [["porcelain", "tile"]], "reject": ["oak", "hardwood"],
     "kind": "revised"},
    {"q": "When is the weekly site meeting?", "accept": [["friday", "fridays"], ["7:30", "7.30"]],
     "reject": ["monday", "mondays", "8:00"], "kind": "revised"},
    {"q": "Which company does the electrical work?", "accept": [["kessler"]], "reject": ["volt"], "kind": "revised"},
    {"q": "What kind of kitchen sink will be installed?", "accept": [["farmhouse", "apron"]], "reject": ["undermount"],
     "kind": "revised"},
    {"q": "Is the skylight still part of the project? Answer yes or no.", "accept": [["no"]], "reject": ["yes"],
     "kind": "cancelled"},
    {"q": "Is the wine fridge still planned? Answer yes or no.", "accept": [["no"]], "reject": ["yes"],
     "kind": "cancelled"},
    {"q": "Will the bathroom get a heated floor? Answer yes or no.", "accept": [["no"]], "reject": ["yes"],
     "kind": "cancelled"},
    {"q": "What is the building permit number?", "accept": [["res-77319"]], "kind": "exact"},
    {"q": "How much was the deposit?", "accept": [["7,800", "7800", "7.8k", "7 800"]], "kind": "exact"},
    {"q": "What is the cabinet order number?", "accept": [["cb-55092"]], "kind": "exact"},
    {"q": "What color temperature should the under-cabinet lights have?",
     "accept": [["2700k", "2700 k", "2,700k", "2,700 k", "2700 kelvin", "2,700 kelvin"]], "kind": "exact"},
    {"q": "When is the rough-in inspection?",
     "accept": [["july 9", "9 july", "july 9th", "9th of july", "jul 9"], ["1:30", "1.30", "13:30"]],
     "kind": "exact"},
    {"q": "What is the lockbox code?", "accept": [["2690"]], "kind": "exact"},
]

SCENARIOS = [
    {"id": "renovation-heldout", "title": "Home renovation (4 sessions, held out)", "turns": RENOVATION,
     "probes": RENOVATION_PROBES},
]
