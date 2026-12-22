import React, { useEffect, useState } from "react";
import { api, type HealthResponse } from "../api/client";

interface Props {
  open: boolean;
  health: HealthResponse | null;
  onClose: () => void;
  onUpdated: (bumpRev?: boolean) => void;
}

export const SystemManagerModal: React.FC<Props> = ({
  open,
  health,
  onClose,
  onUpdated,
}) => {
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [banner, setBanner] = useState<{ kind: "ok" | "error" | "info"; text: string } | null>(
    null
  );

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !busyKey) onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, busyKey, onClose]);

  if (!open) return null;

  const runTask = async (
    key: string,
    infoText: string,
    fn: () => Promise<string>,
    bumpRev = false
  ) => {
    if (busyKey) return;
    setBusyKey(key);
    setBanner({ kind: "info", text: infoText });
    try {
      const okText = await fn();
      setBanner({ kind: "ok", text: okText });
      onUpdated(bumpRev);
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setBusyKey(null);
    }
  };

  const disabled = Boolean(busyKey);

  return (
    <div
      className="sf-modal-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget && !busyKey) onClose();
      }}
    >
      <div className="sf-modal" role="dialog" aria-modal="true" aria-label="데이터 및 모델 관리">
        <div className="sf-modal-header">
          <div>
            <h3 className="panel-title">데이터 · AI 모델 통합 관리</h3>
            <div className="panel-sub" style={{ marginTop: 2 }}>
              게임 데이터 동기화, 아티팩트 빌드 및 예측 모델 재학습을 한 곳에서 실행합니다.
            </div>
          </div>
          <button className="sf-btn sm" disabled={disabled} onClick={onClose}>
            닫기 (ESC)
          </button>
        </div>

        <div className="sf-modal-body">
          {banner && (
            <div className={`status-banner ${banner.kind === "info" ? "" : banner.kind}`}>
              {busyKey && <span className="spinner-inline" style={{ marginRight: 8 }} />}
              {banner.text}
            </div>
          )}

          <div>
            <div className="stat-label" style={{ marginBottom: 8, color: "var(--gold-primary)" }}>
              게임 데이터 · 리소스 아티팩트
            </div>
            <div className="mgmt-grid">
              <div className="mgmt-card">
                <div>
                  <b style={{ color: "var(--text-primary)" }}>오퍼레이터 벡터 · 아티팩트 빌드</b>
                  <div className="panel-sub" style={{ marginTop: 3 }}>
                    현재 서버 {(health?.server || "kr").toUpperCase()} · 오퍼레이터{" "}
                    {health?.operator_count ?? "-"}명 · 로드아웃 {health?.loadout_count ?? "-"}개
                  </div>
                </div>
                <div style={{ display: "flex", gap: 6 }}>
                  <button
                    className="sf-btn sm"
                    style={{ flex: 1 }}
                    disabled={disabled}
                    onClick={() =>
                      runTask(
                        "build",
                        "아티팩트 벡터 재빌드 중...",
                        async () => {
                          const res = await api.systemBuild(false, false);
                          return `벡터 재빌드 완료: ${res.operator_count}명 (스키마 v${res.schema_version})`;
                        },
                        true
                      )
                    }
                  >
                    {busyKey === "build" ? "빌드 중..." : "벡터 재빌드"}
                  </button>
                  <button
                    className="sf-btn sm primary"
                    style={{ flex: 1 }}
                    disabled={disabled}
                    onClick={() =>
                      runTask(
                        "sync-build",
                        "게임데이터 동기화 및 벡터 재빌드 중...",
                        async () => {
                          const res = await api.systemBuild(true, false);
                          return `동기화+빌드 완료: ${res.operator_count}명${
                            res.sync ? ` · SHA ${res.sync.sha}` : ""
                          }`;
                        },
                        true
                      )
                    }
                  >
                    {busyKey === "sync-build" ? "동기화 중..." : "동기화 + 재빌드"}
                  </button>
                </div>
              </div>

              <div className="mgmt-card">
                <div>
                  <b style={{ color: "var(--text-primary)" }}>다국어 이름맵 · 초상화 캐시 · OCR 초상화 DB</b>
                  <div className="panel-sub" style={{ marginTop: 3 }}>
                    Copilot 다국어 이름맵, UI 아이콘(`data/avatars`), 로스터 스캔용 시각 매칭 초상화 DB
                    {health?.portrait_index_count ? ` (${health.portrait_index_count}종 인덱싱됨)` : ""}
                  </div>
                </div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  <button
                    className="sf-btn sm"
                    style={{ flex: 1 }}
                    disabled={disabled}
                    onClick={() =>
                      runTask("names", "다국어 오퍼레이터 이름맵 재생성 중...", async () => {
                        const res = await api.buildOperatorNames();
                        return `이름맵 갱신 완료 (${res.operator_name_count}명)`;
                      })
                    }
                  >
                    {busyKey === "names" ? "갱신 중..." : "이름맵 갱신"}
                  </button>
                  <button
                    className="sf-btn sm"
                    style={{ flex: 1 }}
                    disabled={disabled}
                    onClick={() =>
                      runTask("avatars", "오퍼레이터 UI 아이콘 동기화 중...", async () => {
                        const res = await api.syncAvatars();
                        return `아이콘 동기화 완료: 신규 ${res.downloaded} · 기존 ${res.skipped} · 실패 ${res.failed}`;
                      })
                    }
                  >
                    {busyKey === "avatars" ? "동기화 중..." : "아이콘 동기화"}
                  </button>
                  <button
                    className="sf-btn sm"
                    style={{ flex: 1 }}
                    disabled={disabled}
                    onClick={() =>
                      runTask(
                        "portraits",
                        "로스터 스캔용 시각 매칭 초상화 DB 동기화 중... (최초 1회 수십 초 소요)",
                        async () => {
                          const res = await api.syncPortraits();
                          return `시각 초상화 DB 완료: 총 ${res.indexed_count}종 (신규 ${res.newly_downloaded} · 재사용 ${res.reused_count})`;
                        }
                      )
                    }
                  >
                    {busyKey === "portraits" ? "인덱싱 중..." : "초상화 DB 동기화"}
                  </button>
                </div>
              </div>
            </div>
          </div>

          <div>
            <div className="stat-label" style={{ marginBottom: 8, color: "var(--gold-primary)" }}>
              AI 추론 모델 학습 · 교차검증
            </div>
            <div className="mgmt-grid">
              <div className="mgmt-card">
                <div>
                  <b style={{ color: "var(--text-primary)" }}>Simplex 편성 클리어 예측 모델</b>
                  <div className="panel-sub" style={{ marginTop: 3 }}>
                    유효 학습 샘플 {health?.simplex_trained_samples ?? 0}건 · 최근 정확도{" "}
                    {health?.simplex_last_accuracy != null
                      ? `${(health.simplex_last_accuracy * 100).toFixed(1)}%`
                      : "-"}
                  </div>
                </div>
                <div style={{ display: "flex", gap: 6 }}>
                  <button
                    className="sf-btn sm primary"
                    style={{ flex: 1 }}
                    disabled={disabled}
                    onClick={() =>
                      runTask("simplex-train", "Simplex 모델 학습 중 (25 에폭)...", async () => {
                        const res = await api.trainSimplex(25, {
                          batch_size: 256,
                          cached_only: true,
                        });
                        return `Simplex 학습 완료: ${res.real_record_count}건 · 손실 ${res.final_loss.toFixed(
                          4
                        )} · 정확도 ${(res.real_accuracy * 100).toFixed(1)}%`;
                      })
                    }
                  >
                    {busyKey === "simplex-train" ? "학습 중..." : "모델 학습"}
                  </button>
                  <button
                    className="sf-btn sm danger"
                    disabled={disabled}
                    onClick={() => {
                      if (
                        !window.confirm(
                          "Simplex 체크포인트를 삭제하고 물리 사전분포로 초기화할까요?"
                        )
                      ) {
                        return;
                      }
                      void runTask(
                        "simplex-reset",
                        "Simplex 모델 물리 사전 초기화 중...",
                        async () => {
                          await api.resetSimplex();
                          return "Simplex 모델을 물리 사전분포로 초기화했습니다.";
                        }
                      );
                    }}
                  >
                    물리 초기화
                  </button>
                </div>
              </div>

              <div className="mgmt-card">
                <div>
                  <b style={{ color: "var(--text-primary)" }}>시너지 트랜스포머 모델</b>
                  <div className="panel-sub" style={{ marginTop: 3 }}>
                    학습 샘플 {health?.synergy_trained_samples ?? 0}건 · 방향·거리·재능 연쇄 추론
                  </div>
                </div>
                <button
                  className="sf-btn sm primary"
                  disabled={disabled}
                  onClick={() =>
                    runTask("synergy-train", "시너지 트랜스포머 학습 중 (20 에폭)...", async () => {
                      const res = await api.trainSynergy(20);
                      return `시너지 학습 완료 (기록 ${res.records_used}건 · Top-5 ${(
                        res.top5_recall * 100
                      ).toFixed(1)}% · MRR ${res.mrr.toFixed(3)})`;
                    })
                  }
                >
                  {busyKey === "synergy-train" ? "학습 중..." : "시너지 모델 학습"}
                </button>
              </div>

              <div className="mgmt-card">
                <div>
                  <b style={{ color: "var(--text-primary)" }}>3×3 · 4×3 맵 패턴 코드북</b>
                  <div className="panel-sub" style={{ marginTop: 3 }}>
                    3×3({health?.codebook_k_3x3 ?? "-"}) + 4×3({health?.codebook_k_4x3 ?? "-"}) ·{" "}
                    {health?.codebook_stages ?? "-"}개 맵
                  </div>
                </div>
                <button
                  className="sf-btn sm"
                  disabled={disabled}
                  onClick={() =>
                    runTask("codebook", "3×3 + 4×3 패턴 코드북 재구축 중...", async () => {
                      const res = await api.rebuildCodebook();
                      return `코드북 재구축 완료 (${res.stages}맵 · 3×3=${res.k_3x3} + 4×3=${res.k_4x3})`;
                    })
                  }
                >
                  {busyKey === "codebook" ? "재구축 중..." : "코드북 재학습"}
                </button>
              </div>

              <div className="mgmt-card">
                <div>
                  <b style={{ color: "var(--text-primary)" }}>스테이지 단위 교차검증 스코어보드</b>
                  <div className="panel-sub" style={{ marginTop: 3 }}>
                    누적 클리어 기록 {health?.clear_record_count?.toLocaleString() ?? "-"}건 기반
                    예측·추천 성능 평가
                  </div>
                </div>
                <button
                  className="sf-btn sm"
                  disabled={disabled}
                  onClick={() =>
                    runTask("scoreboard", "스테이지 교차검증 스코어보드 실행 중...", async () => {
                      const res = await api.runScoreboard({
                        k: 10,
                        epochs: 10,
                        max_stages: 40,
                        cached_only: true,
                      });
                      return res.report
                        ? `교차검증 완료 (${res.report.n_records}건 · ${res.report.n_stages}개 스테이지 · ${res.report.n_folds}-fold)`
                        : "교차검증 완료";
                    })
                  }
                >
                  {busyKey === "scoreboard" ? "평가 중..." : "교차검증 실행"}
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
