import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt


def configure_korean_font() -> None:
    candidate_fonts = [
        "Malgun Gothic",  #기본 한글 폰트
        "NanumGothic",
    ]
    available_names = {f.name for f in fm.fontManager.ttflist}

    for font_name in candidate_fonts:
        if font_name in available_names:
            plt.rcParams["font.family"] = font_name
            break

    plt.rcParams["axes.unicode_minus"] = False


def load_project_env(env_path: str | Path | None = None) -> None:
    #env 파일의 open ai api key를 로드
    if env_path is not None:
        load_dotenv(dotenv_path=Path(env_path), override=False)
        return
    root = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    default_env = root / ".env"
    if default_env.exists():
        load_dotenv(dotenv_path=default_env, override=False)
    else:
        load_dotenv(override=False)


# 모듈 임포트 시 .env 및 한글 폰트 로드
load_project_env()
configure_korean_font()


SLOT_CONFIG = {
    # 1) 전체 년도 슬롯 -> 포인트 플롯 (target_year - 5 ~ target_year + 5)
    "전체 년도별 전체 그룹 건담 IP 매출액 예측 모델": {
        "mode": "point_10y",
        "period": "full_year",
        "segment": "group_total",
    },
    "전체 년도별 토이 부문 건담 IP 매출액 예측 모델": {
        "mode": "point_10y",
        "period": "full_year",
        "segment": "toys",
    },
    "전체 년도 게임 부문 건담 IP 매출액 예측 모델": {
        "mode": "point_10y",
        "period": "full_year",
        "segment": "game",
    },
    "전체 년도별 영상/음악 라이선스 부문 건담 IP 매출액 예측 모델": {
        "mode": "point_10y",
        "period": "full_year",
        "segment": "visual_music",
    },
    # 2) 반기별 슬롯 -> 히스토그램 (상반기: 전년 하반기 비교 / 하반기: 당해 상반기 비교)
    "상반기별 전체 그룹 건담 IP 매출액 예측 모델": {
        "mode": "hist_half",
        "period": "1st_half",
        "segment": "group_total",
    },
    "상반기별 토이 부문 건담 IP 매출액 예측 모델": {
        "mode": "hist_half",
        "period": "1st_half",
        "segment": "toys",
    },
    "하반기별 전체 그룹 건담 IP 매출액 예측 모델": {
        "mode": "hist_half",
        "period": "2nd_half",
        "segment": "group_total",
    },
    "하반기별 토이 부문 건담 IP 매출액 예측 모델": {
        "mode": "hist_half",
        "period": "2nd_half",
        "segment": "toys",
    },
}


def plot_ten_year_point_plot(
    years: list[int],
    values_yen: list[float],
    target_year: int,
    slot_label: str,
    unit_label: str = "십억 엔",
):
    """입력 연도 기준 전후 5년(총 10년 폭) 변동을 포인트 플롯으로 시각화합니다."""
    configure_korean_font()
    fig, ax = plt.subplots(figsize=(7.2, 4.0))

    ax.plot(years, values_yen, linestyle="-", linewidth=1.4, color="#93c5fd", zorder=1)
    ax.scatter(years, values_yen, s=55, color="#2563eb", zorder=2, label="예측/추이 포인트")

    if target_year in years:
        idx = years.index(target_year)
        ax.scatter(
            [years[idx]],
            [values_yen[idx]],
            s=110,
            color="#dc2626",
            edgecolors="#ffffff",
            linewidths=1.5,
            zorder=3,
            label=f"선택 연도 ({target_year})",
        )
        ax.annotate(
            f"¥{values_yen[idx]:,.2f}",
            (years[idx], values_yen[idx]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#dc2626",
        )

    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], rotation=30)
    ax.set_xlabel("연도")
    ax.set_ylabel(f"매출액 (¥ {unit_label})")
    ax.set_title(f"{slot_label} ({years[0]}~{years[-1]} 포인트 플롯)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def plot_half_year_histogram(
    base_label: str,
    base_value_yen: float,
    target_label: str,
    target_value_yen: float,
    slot_label: str,
    unit_label: str = "십억 엔",
):
    """반기별 예측액을 직전 비교 구간과 히스토그램(빈 막대)으로 비교합니다."""
    configure_korean_font()
    fig, ax = plt.subplots(figsize=(6.2, 4.0))

    labels = [base_label, target_label]
    values = [float(base_value_yen), float(target_value_yen)]
    bins = [0, 1, 2]

    ax.hist(
        [0.5, 1.5],
        bins=bins,
        weights=values,
        rwidth=0.55,
        color=["#94a3b8", "#2563eb"],
        edgecolor="#1e293b",
    )
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(labels)
    ax.set_ylabel(f"매출액 (¥ {unit_label})")
    ax.set_title(f"{slot_label} — {target_label} vs {base_label}")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for x_pos, val in zip([0.5, 1.5], values):
        ax.text(
            x_pos,
            val,
            f"¥{val:,.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def explain_xai_concise(summary_dict: dict, user_question: str, model_name: str | None = None) -> str:
    """토큰을 최소화해 ML 회귀 근거 및 비교 변동을 XAI 관점으로 설명합니다."""
    load_project_env()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(".env 파일 또는 환경변수에 OPENAI_API_KEY가 설정되어 있지 않습니다.")

    resolved_model = model_name or os.getenv("OPENAI_XAI_MODEL", "gpt-4o-mini")
    llm = ChatOpenAI(model=resolved_model, temperature=0.2, max_tokens=180)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "건담 IP 매출 ML 예측 XAI 어시스턴트입니다. 제공된 JSON 수치만 사용해 "
            "왜 이런 예측값이 나왔는지와 비교 기준 대비 변동을 한국어 3~4문장으로 간결히 설명하세요."
        ),
        ("human", "수치:{data}\n질문:{q}"),
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({
        "data": json.dumps(summary_dict, ensure_ascii=False, separators=(",", ":")),
        "q": user_question.strip() or "해당 연도 예측 근거와 비교 구간 대비 변동을 설명해줘.",
    })