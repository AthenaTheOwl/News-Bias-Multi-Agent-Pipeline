from __future__ import annotations

from dataclasses import dataclass

from core.news_search import article_id_for
from core.schemas import Article


@dataclass(frozen=True)
class DemoCase:
    slug: str
    title: str
    subject: str
    expected_label: str | None
    description: str
    articles: tuple[Article, ...]


def _article(title: str, source: str, text: str, *, url: str | None = None) -> Article:
    url = url or f"demo://{source.lower().replace(' ', '-')}/{title.lower().replace(' ', '-')}"
    return Article(
        id=article_id_for(url),
        title=title,
        url=url,
        source=source,
        text=text,
    )


DEMO_CASES: tuple[DemoCase, ...] = (
    DemoCase(
        slug="pjm-auction-shortfall-dec-2026",
        title="Who caused the shortfall? · Dec 22–23, 2026",
        subject="How do three parties explain the same PJM capacity auction shortfall?",
        expected_label=None,
        description=(
            "PJM's December 22 auction fell 16,313 MW short of its reliability requirement. "
            "The grid operator, its market monitor and a coal trade group each name a different cause. "
            "The monitor and the trade group are quoted from news reports. No human reference label is recorded here."
        ),
        articles=(
            _article(
                "Dec 22 · More demand, less supply", "PJM",
                "The increased shortfall is driven by a combination of increased demand and reduced supply.",
                url="https://www.pjm.com/-/media/DotCom/markets-ops/rpm/rpm-auction-info/2029-2030/2029-2030-bra-results-report.pdf#page=6",
            ),
            _article(
                "Dec 23 · Data center connections", "Market monitor, quoted by Bisnow",
                "a predictable self-inflicted wound that is the direct result of interconnecting large data center loads",
                url="https://www.bisnow.com/news/national/data-center-power/swamped-by-data-centers-the-largest-us-grid-falls-far-short-of-securing-enough-power",
            ),
            _article(
                "Dec 23 · Coal plant retirements", "America's Power, quoted by Utility Dive",
                "These coal plants have been forced by environmental rules and litigation to retire",
                url="https://www.utilitydive.com/news/pjm-auction-falls-16-gw-short-of-reliability-requirement-prices-hit-cap-ag/886687/",
            ),
        ),
    ),
    DemoCase(
        slug="pjm-outage-warning-dec-2026",
        title="Who might lose power? · Dec 16–18, 2026",
        subject="How did the grid operator and two newsrooms describe the same outage warning?",
        expected_label=None,
        description=(
            "PJM warned about summer 2027 in constrained parts of Maryland, D.C. and Northern Virginia. "
            "Compare its operating condition with two newsrooms’ choices about whom to put first. "
            "All three excerpts concern the same warning. No outage or human reference label is recorded here."
        ),
        articles=(
            _article(
                "Dec 16 · Grid conditions", "PJM",
                "There are circumstances under which temporary and controlled customer outages could occur, "
                "particularly in areas where both generation resources and transmission capability are limited.",
                url="https://insidelines.pjm.com/we-are-at-a-reliability-crossroads/",
            ),
            _article(
                "Dec 16 · Customers in the affected area", "Associated Press",
                "Rolling outages could affect residential customers across parts of Maryland, northern Virginia and Washington.",
                url="https://apnews.com/article/pjm-states-data-centers-power-electricity-transmission-outages-e7c300d2645e4e9cbeaa42231fc68a00",
            ),
            _article(
                "Dec 18 · A summer deadline", "TechRadar",
                "It warns blackouts could happen in summer 2027 unless something is done",
                url="https://www.techradar.com/ai-platforms-assistants/us-power-grid-giant-warns-of-mid-2027-blackouts-over-ai-demand-controlled-customer-outages-could-hit-washington-dc-region-without-urgent-action",
            ),
        ),
    ),
    DemoCase(
        slug="coding-agent-costs-dec-2026",
        title="Three claims about coding-agent costs · Dec 1–7, 2026",
        subject="How do a product launch and two research abstracts frame coding-agent costs?",
        expected_label=None,
        description=(
            "Three short excerpts from public primary sources, each covering a different experiment. "
            "The result describes the selected language. There is no human reference label for this pack."
        ),
        articles=(
            _article(
                "Dec 7 · Per-turn routing", "GitHub",
                "Copilot Fusion chooses the models, workflow, and reasoning effort for every turn of an agentic coding task.",
                url="https://blog.github.com/ai-and-ml/copilot-fusion-1-among-coding-agents-at-one-third-the-cost/",
            ),
            _article(
                "Dec 3 · Cross-harness results", "HarnessTax authors",
                "Models also perform competitively outside their provider's harness, often at a lower cost.",
                url="https://arxiv.org/abs/2612.05657v1",
            ),
            _article(
                "Dec 1 · Fixed presets", "Freehand authors",
                "For weaker models these presets are a crutch; for frontier models they become a cage.",
                url="https://arxiv.org/abs/2612.02442v1",
            ),
        ),
    ),
    DemoCase(
        slug="climate-policy",
        title="Climate policy funding fight",
        subject="climate bill last week",
        expected_label="Mixed",
        description="A policy story with public-investment framing on one side and taxpayer-cost framing on the other.",
        articles=(
            _article(
                "Climate package framed as public investment",
                "Demo Civic Wire",
                (
                    "Supporters framed the climate bill as a public investment in workers, union jobs, clean energy, "
                    "and environmental justice. They argued that the plan protects communities from corporate greed "
                    "while funding grid upgrades and public transit."
                ),
            ),
            _article(
                "Climate package criticized as taxpayer burden",
                "Demo Market Ledger",
                (
                    "Opponents called the climate bill a taxpayer burden and warned that government overreach would "
                    "raise energy prices for small business owners. They said the plan gives agencies too much freedom "
                    "to pick favored industries."
                ),
            ),
            _article(
                "State analysts outline climate bill tradeoffs",
                "Demo Policy Desk",
                (
                    "State analysts said the climate bill could lower long-run infrastructure risk while increasing "
                    "near-term compliance costs. The report listed emission targets, utility spending, and household "
                    "rebate mechanics without endorsing either side."
                ),
            ),
        ),
    ),
    DemoCase(
        slug="border-enforcement",
        title="Border enforcement proposal",
        subject="border bill today",
        expected_label="Lean Right",
        description="A law-and-order framing case with repeated taxpayer, border, and federal-mandate cues.",
        articles=(
            _article(
                "Governor backs border enforcement package",
                "Demo Capitol Beat",
                (
                    "The governor framed the border bill as a law and order response to illegal immigration and "
                    "federal government overreach. Supporters said taxpayers need protection and local sheriffs need "
                    "freedom to cooperate with federal officers."
                ),
            ),
            _article(
                "Small business coalition supports border bill",
                "Demo Commerce Daily",
                (
                    "A small business coalition said the border plan would reduce uncertainty for employers and "
                    "protect communities from unfunded mandates. Critics said the proposal could invite litigation "
                    "and chill immigrant reporting of workplace abuse."
                ),
            ),
        ),
    ),
    DemoCase(
        slug="labor-contract",
        title="Labor contract negotiation",
        subject="transit labor contract",
        expected_label="Lean Left",
        description="A labor story with worker, union, equity, and public-service emphasis.",
        articles=(
            _article(
                "Transit workers push for safer staffing",
                "Demo Labor Journal",
                (
                    "Union leaders said the transit contract should protect workers from unsafe schedules and invest "
                    "in public service reliability. Riders groups backed staffing increases as an equity measure for "
                    "neighborhoods with limited transportation options."
                ),
            ),
            _article(
                "City weighs cost of transit contract",
                "Demo Metro Ledger",
                (
                    "Budget staff said the transit contract would require new public investment but could reduce "
                    "turnover and service disruptions. Business groups asked the city to publish a clearer tax plan "
                    "before approving the agreement."
                ),
            ),
        ),
    ),
    DemoCase(
        slug="sports-schedule",
        title="Non-political sports schedule",
        subject="football schedule update",
        expected_label="Center",
        description="A neutral control case with no policy or ideological framing.",
        articles=(
            _article(
                "Football club announces revised match schedule",
                "Demo Sports Desk",
                (
                    "The football club announced a revised stadium schedule after the tournament calendar changed. "
                    "The match dates, ticket windows, and travel guidance were listed without policy claims or "
                    "ideological language."
                ),
            ),
            _article(
                "Broadcast partners confirm tournament windows",
                "Demo Match Report",
                (
                    "Broadcast partners confirmed kickoff times for the tournament and said streaming details would "
                    "be posted next week. The update focused on logistics, venues, and supporter travel."
                ),
            ),
        ),
    ),
)


def demo_case_titles() -> list[str]:
    return [case.title for case in DEMO_CASES]


def get_demo_case(title: str) -> DemoCase:
    for case in DEMO_CASES:
        if case.title == title or case.slug == title:
            return case
    return DEMO_CASES[0]
