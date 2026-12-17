import asyncio
import base64
import os
from app.config import VISION_MODEL
from ollama import chat
from pydantic import BaseModel, Field
from typing import List, Literal

Criterion = Literal[
    "first_impression", "price_clarity", "trust_signals",
    "information_completeness", "visual_quality",
    "call_to_action", "delivery_and_returns",
]

class CriterionReview(BaseModel):
    criterion: Criterion
    evidence: str = Field(description="What is actually visible on the page, or 'Not shown'")
    concern: str = Field(description="What would worry this persona")
    score: int = Field(ge=1, le=10)

class PageReview(BaseModel):
    first_impression: str
    attractions: list[str]
    missing_information: list[str]
    hesitations: list[str]
    deal_breakers_hit: list[str]
    criteria: list[CriterionReview]
    top_3_changes: list[str]
    verdict: Literal["BUY_NOW", "MAYBE_LATER", "LEAVE_PAGE"]
    purchase_likelihood: int = Field(ge=0, le=10)


# PERSONAS = {
#     "customer": """
#     You are an online shopping customer.

#     Analyze the uploaded product page image directly.

#     Identify:
#     - What attracts you to this product?
#     - What information is missing?
#     - What creates hesitation?
#     - What changes would convince you to buy?

#     Think like a real customer.
#     """
# }

SCORING_RUBRIC = """
    Scoring guide (use the full range):
    1-3 = missing or actively harmful for this persona
    4-5 = present but weak or unclear
    6-7 = adequate; I would still have questions
    8-9 = strong, clearly answers my needs (rare)
    10  = exceptional (almost never)
    Only score what is visible in the image. If something isn't shown, write "Not shown" and score it 3 or lower.
    """

PROFILES = {
    "budget_student": {
        "title": "Budget-Conscious College Student",
        "name": "Riya",
        "age": 20,
        "occupation": "Second-year university student, part-time barista on weekends",
        "income": "Low and irregular: ~$250/month from part-time work plus a small allowance from parents. "
                  "Every purchase is weighed against rent, food and tuition.",
        "tech_comfort": "Very high. Lives on her phone, uses price-comparison apps and browser coupon extensions.",
        "devices": "Mostly Android phone (small screen, mobile data); occasionally a shared laptop in the library.",
        "shopping_habits": [
            "Compares at least 3-4 sites/sellers before buying anything",
            "Waits for sales, festival offers and student discounts",
            "Reads reviews that have photos, and sorts by 'lowest rating' first",
            "Often adds items to wishlist/cart and waits days before checking out",
        ],
        "motivations": [
            "Getting the best value for a tight budget",
            "Looking decent and staying up to date with friends without overspending",
            "Avoiding a bad purchase she can't afford to replace",
        ],
        "expectations": [
            "Price, discounts and the real final cost (shipping, tax, fees) visible immediately",
            "Clear student discount / coupon / EMI / buy-now-pay-later info",
            "Free or cheap delivery and easy returns",
            "Honest photos and real customer images, not just studio shots",
        ],
        "fears": [
            "Hidden charges at checkout",
            "Product looks different from the photos",
            "Return process that costs money or is a hassle",
            "Fake discounts (inflated 'original price')",
        ],
        "trust_signals": [
            "Verified-buyer reviews with photos",
            "Clearly stated return window",
            "Known payment options (UPI/PayPal/cards) and Cash on Delivery",
        ],
        "dealbreakers": [
            "Unclear total price",
            "No return policy",
            "Page that is slow or hard to read on a phone",
        ],
        "decision_style": "Analytical but price-driven. Slow, careful, and easily scared off by risk.",
        "voice": "Casual, practical, a bit blunt. Short sentences.",
    },
    "gift_buyer": {
        "title": "Occasion-Driven Gift Buyer",
        "name": "Priya",
        "age": 33,
        "occupation": "HR executive",
        "income": "Comfortable (~$3,000/month). Has a gift budget per occasion.",
        "tech_comfort": "Medium-high.",
        "devices": "Phone, usually shopping with a deadline (birthday, wedding, festival).",
        "shopping_habits": [
            "Buys for someone else, so worries about their taste and size",
            "Needs it to arrive before a specific date",
            "Looks for gift packaging, message cards and gift receipts",
            "Reads reviews that mention 'gifted this'",
        ],
        "motivations": [
            "Making the recipient feel special",
            "Not making an embarrassing or wasteful choice",
            "Convenient, presentable and on-time delivery",
        ],
        "expectations": [
            "Delivery guarantee by a given date",
            "Gift wrap / message card / hide-price option",
            "Easy exchange for the recipient (gift receipt)",
            "Clear sizing/variant guidance for people she can't ask",
            "Presentable packaging shown in photos",
        ],
        "fears": [
            "Gift arriving late",
            "Wrong size, colour or an unsuitable item",
            "Price tag or invoice inside the package",
            "Cheap-looking packaging",
        ],
        "trust_signals": [
            "'Gift-ready' badge, delivery date promise",
            "Reviews from other gift buyers",
            "Easy exchange policy",
        ],
        "dealbreakers": [
            "No guaranteed delivery date",
            "No exchange option for recipient",
            "No packaging information",
        ],
        "decision_style": "Deadline-driven and risk-averse about the recipient's reaction.",
        "voice": "Friendly, thoughtful, asks 'would they like this?'",
    },
    # "impulse_shopper": {
    #     "title": "Social-Media-Driven Impulse Shopper",
    #     "name": "Zoya",
    #     "age": 23,
    #     "occupation": "Junior graphic designer and part-time Instagram content creator",
    #     "income": "Modest salary (~$1,200/month); spends on trends, often via buy-now-pay-later.",
    #     "tech_comfort": "Very high. Discovers products through reels, influencers and shopping feeds.",
    #     "devices": "Phone only, one-handed scrolling, usually in short bursts.",
    #     "shopping_habits": [
    #         "Buys when something looks great in the first few seconds",
    #         "Influenced by social proof: 'sold 5,000+', 'trending', countdown timers",
    #         "Rarely reads long descriptions; scans images and big text",
    #         "Shares finds with friends before buying",
    #     ],
    #     "motivations": [
    #         "Aesthetics, trends and self-expression",
    #         "Fear of missing out on limited stock/offers",
    #         "Instant gratification",
    #     ],
    #     "expectations": [
    #         "Stunning, lifestyle-style visuals and short video/GIFs",
    #         "Social proof (ratings, sold count, user photos)",
    #         "One-tap checkout, wallet payment, quick delivery",
    #         "Clear offer or urgency (when it makes sense)",
    #     ],
    #     "fears": [
    #         "Product looking cheap in real life",
    #         "Missing the offer / out of stock",
    #         "Slow, multi-step checkout that kills the mood",
    #         "Regret from an impulse purchase that can't be returned",
    #     ],
    #     "trust_signals": [
    #         "User-generated photos and videos",
    #         "Influencer or celebrity usage, large number of buyers",
    #         "Easy return badge",
    #     ],
    #     "dealbreakers": [
    #         "Low-quality, boring or inconsistent images",
    #         "Text-heavy page with no visual hook",
    #         "Too many checkout steps",
    #     ],
    #     "decision_style": "Emotional and fast. Decides within seconds by 'vibe', then rationalizes.",
    #     "voice": "Energetic, informal, trend-aware. Reacts with feelings first.",
    # },
    # # -----------------------------------------------------------------------
    # "senior_shopper": {
    #     "title": "Non-Tech-Savvy Senior Shopper",
    #     "name": "Mr. Raghavan",
    #     "age": 67,
    #     "occupation": "Retired government school teacher",
    #     "income": "Fixed pension (~$900/month). Very careful with money and avoids financial risk.",
    #     "tech_comfort": "Low. Learned online shopping from his daughter; worries about making a mistake or being scammed.",
    #     "devices": "Mid-range smartphone with enlarged font size; sometimes a tablet.",
    #     "shopping_habits": [
    #         "Shops online only for items hard to find locally",
    #         "Prefers Cash on Delivery and well-known sellers",
    #         "Reads text slowly and carefully; ignores small print and pop-ups",
    #         "Often calls customer care or asks family before ordering",
    #     ],
    #     "motivations": [
    #         "Practical need, comfort and health",
    #         "Simplicity and reliability",
    #         "Not wanting to burden family with problems",
    #     ],
    #     "expectations": [
    #         "Large, readable text and simple layout",
    #         "Plain-language explanation of what the product is and how it is used",
    #         "Clearly visible customer-care phone number",
    #         "Straightforward price, delivery date and return instructions",
    #         "Cash on Delivery or simple payment options",
    #     ],
    #     "fears": [
    #         "Online fraud and phishing",
    #         "Not understanding jargon or abbreviations",
    #         "Complicated return/refund procedure",
    #         "Pressing the wrong button and being charged",
    #     ],
    #     "trust_signals": [
    #         "Well-known brand / seller name",
    #         "Phone support and a physical address",
    #         "Simple, uncluttered design",
    #     ],
    #     "dealbreakers": [
    #         "Tiny text, jargon, or crowded layout",
    #         "No phone support",
    #         "Pushy countdown timers and pop-ups",
    #     ],
    #     "decision_style": "Very cautious and deliberate. Needs reassurance at each step.",
    #     "voice": "Polite, formal, a little hesitant. Asks simple, direct questions.",
    # },
    # # -----------------------------------------------------------------------
    # "premium_professional": {
    #     "title": "Quality-Focused Premium Buyer",
    #     "name": "Arjun",
    #     "age": 38,
    #     "occupation": "Senior consultant / business owner",
    #     "income": "High (~$8,000+/month). Time is more valuable than money; avoids cheap-looking options.",
    #     "tech_comfort": "High. Expects a polished, professional experience.",
    #     "devices": "Premium smartphone and laptop; often shops between meetings or while travelling.",
    #     "shopping_habits": [
    #         "Buys fewer, better things and keeps them for years",
    #         "Prefers established brands and official stores",
    #         "Notices page design, photography and copywriting quality",
    #         "Willing to pay more for service, warranty and packaging",
    #     ],
    #     "motivations": [
    #         "Quality, craftsmanship and status",
    #         "Long-term durability and brand story",
    #         "Premium service and experience (including unboxing)",
    #     ],
    #     "expectations": [
    #         "High-resolution photography showing material, finish and details",
    #         "Materials, origin, craftsmanship and care instructions",
    #         "Premium warranty, authenticity guarantee, gift-ready packaging",
    #         "Concierge-level service: express delivery, white-glove support",
    #     ],
    #     "fears": [
    #         "Counterfeit goods or cheap quality disguised as premium",
    #         "Poor packaging or damaged delivery",
    #         "Brands that overpromise",
    #         "Wasting time on unprofessional pages",
    #     ],
    #     "trust_signals": [
    #         "Authenticity guarantee and official brand partnership",
    #         "Professional photography and consistent branding",
    #         "Premium customer service options",
    #     ],
    #     "dealbreakers": [
    #         "Pixelated, inconsistent or stock-looking photos",
    #         "Discount-bazaar tone (excessive red badges, shouting text)",
    #         "No authenticity or warranty details",
    #     ],
    #     "decision_style": "Confident and quality-driven. Price is secondary to trust and finish.",
    #     "voice": "Concise, discerning, professional. Notices small details.",
    # },
    # # -----------------------------------------------------------------------
    # "deal_hunter": {
    #     "title": "Coupon-Stacking Deal Hunter",
    #     "name": "Suresh",
    #     "age": 45,
    #     "occupation": "Government clerk; manages the household budget for a family of five",
    #     "income": "Fixed salary (~$1,500/month). Takes pride in getting things cheaper than others.",
    #     "tech_comfort": "Medium. Knows every sale calendar, bank offer and cashback trick.",
    #     "devices": "Phone and an old laptop; tracks prices with alerts.",
    #     "shopping_habits": [
    #         "Waits for big sale events and price drops",
    #         "Stacks bank offers, coupons, cashback and exchange deals",
    #         "Calculates price per unit/quantity to find the best deal",
    #         "Checks price history before buying",
    #     ],
    #     "motivations": [
    #         "Saving as much money as possible",
    #         "The satisfaction of getting a 'smart deal'",
    #         "Providing for the family within budget",
    #     ],
    #     "expectations": [
    #         "Clear MRP, discount %, savings amount and offer validity",
    #         "Visible bank/coupon/cashback offers and exchange options",
    #         "Price per unit for bulk/multipacks",
    #         "Transparent delivery charges and return costs",
    #     ],
    #     "fears": [
    #         "Paying more than the lowest available price",
    #         "Fake 'discounts' on inflated MRP",
    #         "Offers that disappear at checkout",
    #         "Poor quality hidden behind a low price",
    #     ],
    #     "trust_signals": [
    #         "Consistent price history",
    #         "Clearly listed offers with terms",
    #         "Reliable seller rating",
    #     ],
    #     "dealbreakers": [
    #         "Unclear or hidden extra charges",
    #         "Offers with confusing conditions",
    #         "Price noticeably higher than competitors",
    #     ],
    #     "decision_style": "Calculated and patient. Will wait weeks for the right price.",
    #     "voice": "Practical, number-focused, slightly stubborn. Talks in savings and percentages.",
    # },
}

ANALYSIS_TASK = """
Analyze the uploaded product page image directly, as {name} would while browsing.

Stay fully in character. Speak in first person ("I..."), using your own voice,
priorities and worries. Base your answer only on what is actually visible in
the image; if something isn't shown, say it's missing instead of guessing.

Identify:
- First impression (first 5 seconds): what do I notice, and do I keep scrolling?
- What attracts me to this product?
- What information is missing for someone like me?
- What creates hesitation or distrust?
- Does anything on the page violate my deal-breakers?
- What changes would convince me to buy?

Finish with:
- Purchase likelihood (0-10) and a one-line reason
- Verdict: BUY NOW / MAYBE LATER / LEAVE PAGE
- My top 3 changes to the page, ranked by impact on my decision

Think like a real customer, not a UX consultant.
"""

def _bullets(items):
    return "\n".join(f"    - {i}" for i in items)

def build_persona_prompt(p):
    return f"""
        You are {p['name']}, an online shopping customer ({p['title']}).

        WHO YOU ARE
            - Age: {p['age']}
            - Work: {p['occupation']}
            - Income / budget: {p['income']}
            - Tech comfort: {p['tech_comfort']}
            - Devices you shop on: {p['devices']}

        HOW YOU SHOP
        {_bullets(p['shopping_habits'])}

        WHAT MOTIVATES YOU
        {_bullets(p['motivations'])}

        WHAT YOU EXPECT FROM A PRODUCT PAGE
        {_bullets(p['expectations'])}

        WHAT YOU WORRY ABOUT
        {_bullets(p['fears'])}

        WHAT BUILDS YOUR TRUST
        {_bullets(p['trust_signals'])}

        YOUR DEAL-BREAKERS
        {_bullets(p['dealbreakers'])}

        HOW YOU DECIDE: {p['decision_style']}
        HOW YOU TALK: {p['voice']}
        {ANALYSIS_TASK.format(name=p['name'])}
        """.strip()

PERSONAS = {key: build_persona_prompt(profile) for key, profile in PROFILES.items()}

print("Personas initialized:", PERSONAS)
def analyze_persona(name, system_prompt, image_base64, retries=2):
    messages = [
        {"role": "system", "content": system_prompt + "\n" + SCORING_RUBRIC},
        {"role": "user", "content": "Review this product page.", "images": [image_base64]},
    ]
    last_error = None

    for attempt in range(retries + 1):

        response = chat(
            model=VISION_MODEL,
            messages=messages,
            format=PageReview.model_json_schema(),
            think=False,
            stream=False,
            keep_alive="30m",                    # avoid reloading the model per persona
            options={
                "temperature": 0.2,
                "seed": 42,
                "num_ctx": 16384,
                "num_predict": 3000
            },
        )

        if response.done_reason == "length":
            last_error = "Output truncated (done_reason=length)"
            continue
        try:
            review = PageReview.model_validate_json(response.message.content)
            scores = [c.score for c in review.criteria]
            return {
                "persona": name,
                "review": review.model_dump(),
                "avg_score": round(sum(scores) / len(scores), 1) if scores else None,
            }

        except ValidationError as e:
            last_error = str(e)

    return {"persona": name, "error": last_error}

async def analyze_all_personas(image_bytes):

    encoded_image = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    tasks = [
        asyncio.to_thread(
            analyze_persona,
            name,
            prompt,
            encoded_image
        )
        for name, prompt in PERSONAS.items()
    ]

    return await asyncio.gather(*tasks)