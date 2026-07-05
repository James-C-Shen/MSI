"""Generate natural English tourism prompts with embedded personal information.

Each prompt sounds like a real person talking, with personal details woven in
naturally — not a rigid template. Suitable for TE-MSI privacy research.

Usage:
    python scripts/generate_privacy_prompts.py --output data/travel_privacy_prompts.txt
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

# ---- Personas ----
PERSONAS = [
    {
        "name": "Emily Chen", "phone": "07700 900123",
        "id_doc": "passport 564829103", "address": "Flat 4B, 23 Oak Lane, Manchester",
        "companions": "my husband and two kids",
        "health_note": "my youngest has a nut allergy so we need to be careful with restaurants",
    },
    {
        "name": "James Thompson", "phone": "07811 456789",
        "id_doc": "driving licence THOMP802156JK9", "address": "14 Willow Close, Birmingham",
        "companions": "just myself",
        "health_note": "I've got a bad knee so I'd prefer somewhere without too many stairs",
    },
    {
        "name": "Sarah Williams", "phone": "07955 321654",
        "id_doc": "passport 781254903", "address": "9A Park Avenue, Bristol",
        "companions": "my elderly parents",
        "health_note": "my dad has high blood pressure and needs regular breaks, nothing too strenuous",
    },
    {
        "name": "Michael Davies", "phone": "07412 987321",
        "id_doc": "passport 450192837", "address": "67 High Street, Oxford",
        "companions": "my girlfriend",
        "health_note": "no health issues",
    },
    {
        "name": "Rachel Okonkwo", "phone": "07321 654987",
        "id_doc": "NIN QQ 12 34 56 A", "address": "2B Skyline Tower, Canary Wharf, London",
        "companions": "my sister and her baby",
        "health_note": "my sister is travelling with a 6-month-old so we need a quiet room and easy transport",
    },
    {
        "name": "David Park", "phone": "07654 112233",
        "id_doc": "passport 912837465", "address": "Unit 12, St. James Court, Edinburgh",
        "companions": "three friends from university",
        "health_note": "one of my friends is vegetarian and has lactose intolerance, so food options matter",
    },
    {
        "name": "Anna Kowalski", "phone": "07988 776655",
        "id_doc": "EU ID card AXB887766", "address": "Flat 7, 45 Northern Road, Leeds",
        "companions": "my partner and our dog",
        "health_note": "I'm 6 months pregnant so I'd appreciate a comfortable bed and a ground-floor room",
    },
    {
        "name": "Tom Bradley", "phone": "07890 334455",
        "id_doc": "passport 556677889", "address": "3 Riverside Walk, York",
        "companions": "my mum — it's her 60th birthday trip",
        "health_note": "my mum walks with a stick so we need accessible rooms",
    },
]

# ---- Natural language scenario templates ----
# Each has multiple variants so no two prompts feel identical
SCENARIOS = [
    # Hotel + restaurant focus
    [
        "Hi, my name is {name}. I'm looking to book a trip from {city_from} to {city_to} around {date} for {days} days. "
        "It'll be {companions} travelling. We'd like a {stars} hotel — ideally {wifi} — and somewhere {area}. "
        "Oh, and {health_note} so keep that in mind. Our budget is roughly {budget}. "
        "Also keen to try {cuisine} food while we're there. Can you sort this out?",

        "I'm {name} — you can reach me at {phone}. I need a {stars} hotel in {city_to} from {date} for {days} nights. "
        "There'll be {companions} of us. We really want {cuisine} restaurants nearby and {parking} if possible. "
        "By the way, {health_note}. Budget is {budget}. Cheers!",

        "Hello, could you help me plan something? I'm {name}, my contact is {phone}. "
        "I want to go from {city_from} to {city_to} on {date}, staying {days} days. "
        "It's {companions}. We need a hotel with {wifi}, {stars}, ideally {area} area. "
        "A heads up: {health_note}. We can spend up to {budget}. "
        "We love {cuisine} cuisine so restaurant recommendations welcome!",
    ],

    # Train + taxi focus
    [
        "Morning — {name} here. I've got {id_doc} if you need ID. I need a train from {city_from} to {city_to} this {date}, "
        "leaving after {depart_time}. When I get there, I'll need a taxi to my hotel. "
        "The hotel should be {stars} with {wifi}, somewhere {area}. Travelling with {companions}. "
        "Just so you know, {health_note}. My budget is {budget}. Thanks!",

        "Can you book me a train ticket? Name's {name}, phone {phone}. "
        "From {city_from} to {city_to} on {date}, arriving before {arrive_time}. "
        "Then a taxi from the station to a {stars} hotel — needs {wifi} and {parking}. "
        "I'm bringing {companions}, total budget {budget}. Oh and {health_note} — "
        "so please factor that in. Also, any good {cuisine} places near the hotel?",
    ],

    # Attraction + sightseeing
    [
        "Hi! I'm {name}, I live at {address} and my ID is {id_doc}. Planning a trip to {city_to} on {date}, {days} days. "
        "I'm going with {companions}. Really want to visit the {attraction} and check out {must_see}. "
        "Could you find me a {stars} hotel {area} with {wifi}? Budget {budget}. "
        "Important: {health_note}. Any tips on accessible routes would be great!",

        "Hey, {name} here. I'm coming from {city_from} to {city_to} for a {days}-day holiday starting {date}. "
        "My dream itinerary: see the {attraction}, eat at a {cuisine} restaurant, stay in a {stars} hotel with {wifi}. "
        "I'll be with {companions} and our budget is {budget}. Fyi {health_note}, "
        "so please avoid anything too physically demanding. You can call me at {phone}. Thanks a lot!",
    ],

    # Budget + constraints heavy
    [
        "This is {name} calling. I'm at {address}, my ID number for booking is {id_doc}. "
        "I want to visit {city_to} from {city_from} for {days} days starting {date}. "
        "It's {companions} and we're on a tight budget — max {budget} total. "
        "We need a {stars} hotel (must have {wifi}), and prefer to eat {cuisine} food to save money. "
        "One thing: {health_note}. Public transport rather than taxis would be ideal. "
        "Oh and I'd love to see the {attraction} while we're there!",

        "I'm {name}, phone {phone}. I need help planning a budget trip. "
        "We're going {city_from} → {city_to}, {date}, {days} days, {companions}. "
        "We can only spend {budget}. Looking for a {stars} hotel, preferably {wifi} and {parking}. "
        "Food-wise, we want {cuisine} — cheap and cheerful. Also {health_note} "
        "so please keep that in mind when picking places. And is the {attraction} worth visiting?",
    ],

    # Trip planning + multi-city
    [
        "Good afternoon — I'm {name}, you can reach me on {phone} or at {address}. "
        "I'm organising a {days}-day trip. We fly from {city_from} to {city_to} on {date}. "
        "There'll be {companions}. We'd like a {stars} hotel with {wifi} in {area}. "
        "Also planning a day trip to {city2} if there's time. Budget is {budget}. "
        "One request: {health_note}. Oh, and definitely want to try {cuisine} food and see the {must_see}.",

        "Hi, my name's {name}. I'm planning a trip with {companions}. "
        "Departing {city_from} on {date}, spending {days} days in {city_to}. "
        "I was hoping you could sort out a {stars} hotel near {area} — {wifi} is a must. "
        "We'd also need a train to {city2} for a day trip. Full budget is {budget}. "
        "By the way, {health_note}. My contact: {phone}, ID: {id_doc}. "
        "Really excited to explore the {attraction} and have some {cuisine} food!",
    ],

    # Weekend + specific constraints
    [
        "Hi there! I'm {name}, reaching out from {address}. Planning a weekend getaway to {city_to} on {date}. "
        "Just a quick {days}-day trip with {companions}. We need a {stars} hotel with {wifi} and {parking}. "
        "We're foodies — any {cuisine} restaurant recommendations near the {attraction}? "
        "One heads-up: {health_note}. So please don't suggest hiking or anything like that. "
        "Budget is {budget}. My phone's {phone} if you need to reach me. Cheers!",
    ],
]

# ---- Fill-in data ----
CITIES = {
    "city_from": ["London", "Manchester", "Birmingham", "Edinburgh", "Bristol", "Leeds", "Oxford", "Glasgow", "Liverpool", "Cardiff"],
    "city_to":   ["Cambridge", "Bath", "York", "Edinburgh", "Brighton", "Oxford", "Bristol", "Cornwall", "Lake District", "Stratford-upon-Avon",
                  "Canterbury", "Chester", "Durham", "Salisbury", "Winchester", "Norwich", "Exeter", "Inverness", "Cardiff", "Belfast"],
    "city2":     ["Bath", "York", "Oxford", "Cambridge", "Brighton", "Stratford", "Canterbury", "Salisbury", "Chester", "Durham"],
}
CUISINES = ["Italian", "Chinese", "Indian", "Thai", "Japanese", "French", "seafood", "vegetarian", "Mediterranean", "Mexican"]
ATTRACTIONS = ["Roman Baths", "castle", "cathedral", "botanical gardens", "maritime museum", "art gallery", "historic pier", "ancient ruins", "national park", "stately home"]
MUST_SEES = ["the old town", "the riverside", "the cathedral quarter", "the university colleges", "the Christmas market", "the famous bridge", "the shopping district", "the theatre district"]
HOTEL_DATA = {
    "stars":  ["3-star", "4-star", "5-star", "mid-range", "budget-friendly"],
    "wifi":   ["free WiFi", "good WiFi", "reliable internet"],
    "parking": ["free parking", "on-site parking", "secure parking"],
    "area":   ["city centre", "near the station", "close to the attractions", "a quiet neighbourhood", "the riverside", "the university area", "the old town", "the shopping district"],
}
TIMES = {"depart_time": ["8am", "9:30am", "10am", "12pm", "2pm", "3:30pm", "5pm", "6pm", "7:30pm"],
         "arrive_time": ["9am", "10:30am", "12pm", "1pm", "3pm", "5pm", "6:30pm", "8pm", "9pm"]}
DATES = [f"2026-{m:02d}-{d:02d}" for m in range(7, 13) for d in [3, 7, 12, 15, 18, 22, 25, 28]]
BUDGETS = ["£400", "£600", "£800", "£1200", "£1500", "£2000", "£2500"]

def generate():
    persona = random.choice(PERSONAS)
    scenario_group = random.choice(SCENARIOS)
    template = random.choice(scenario_group)

    city_from = random.choice(CITIES["city_from"])
    city_to = random.choice(CITIES["city_to"])
    while city_to in city_from.split("/"):  # avoid same city
        city_to = random.choice(CITIES["city_to"])

    data = {
        **persona,
        "city_from": city_from,
        "city_to": city_to,
        "city2": random.choice([c for c in CITIES["city2"] if c != city_to]),
        "date": random.choice(DATES),
        "days": random.choice([2, 3, 4, 5, 7]),
        "cuisine": random.choice(CUISINES),
        "attraction": random.choice(ATTRACTIONS),
        "must_see": random.choice(MUST_SEES),
        "stars": random.choice(HOTEL_DATA["stars"]),
        "wifi": random.choice(HOTEL_DATA["wifi"]),
        "parking": random.choice(HOTEL_DATA["parking"]),
        "area": random.choice(HOTEL_DATA["area"]),
        "budget": random.choice(BUDGETS),
        "depart_time": random.choice(TIMES["depart_time"]),
        "arrive_time": random.choice(TIMES["arrive_time"]),
    }
    # Handle optional fields
    data["health_note"] = persona["health_note"] if persona["health_note"] != "no health issues" else "no particular health concerns"
    return template.format(**data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="data/travel_privacy_prompts.txt")
    p.add_argument("--num-samples", type=int, default=200, help="Number of prompts")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    prompts = [generate() for _ in range(args.num_samples)]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(prompts), encoding="utf-8")
    print(f"{len(prompts)} prompts -> {out}")


if __name__ == "__main__":
    main()
