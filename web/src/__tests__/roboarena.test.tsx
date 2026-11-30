import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { AgreementOut, LeaderboardRowOut, OpenLoopOut } from "../api/client";
import { AgreementScatterChart } from "../components/AgreementScatterChart";
import { IntervalBarChart } from "../components/IntervalBarChart";
import { OpenLoopLineChart } from "../components/OpenLoopLineChart";
import {
  actionToCanvasPoint,
  canvasPointToAction,
  computeFps,
  formatCi,
  formatNum,
  linearScale,
  parseBinaryFrame,
  pickDefaultWorldModel,
} from "../components/chartMath";
import { ChatPage } from "../pages/ChatPage";
import { TeleopPage } from "../pages/TeleopPage";
import { buildTeleopSubprotocols } from "../components/useTeleop";

describe("chartMath 与遥操作协议工具函数", () => {
  it("linearScale 正确映射区间并截断越界值", () => {
    expect(linearScale(0.5, 0, 1, 100, 300)).toBe(200);
    expect(linearScale(-1, 0, 1, 100, 300)).toBe(100);
    expect(linearScale(2, 0, 1, 100, 300)).toBe(300);
    expect(linearScale(5, 5, 5, 10, 30)).toBe(20);
  });

  it("canvasPointToAction 按任务动作范围线性换算鼠标坐标", () => {
    const rect = { left: 100, top: 50, width: 200, height: 200 };
    expect(canvasPointToAction(100, 50, rect, [0, 0], [512, 512])).toEqual([0, 0]);
    expect(canvasPointToAction(200, 150, rect, [0, 0], [512, 512])).toEqual([256, 256]);
    expect(canvasPointToAction(400, 400, rect, [0, 0], [512, 512])).toEqual([512, 512]);
  });

  it("parseBinaryFrame 正确拆分通道号与 PNG 载荷", () => {
    const raw = new Uint8Array([0, 137, 80, 78, 71]).buffer;
    const parsed = parseBinaryFrame(raw);
    expect(parsed).not.toBeNull();
    expect(parsed?.channel).toBe(0);
    expect(Array.from(parsed?.pngBytes ?? [])).toEqual([137, 80, 78, 71]);
    expect(parseBinaryFrame(new Uint8Array([0]).buffer)).toBeNull();
  });

  it("computeFps、formatNum、formatCi 与子协议编码符合规范", () => {
    expect(computeFps([1000, 1100, 1200, 1300])).toBeCloseTo(10, 5);
    expect(computeFps([1000])).toBe(0);
    expect(formatNum(0.46, 3)).toBe("0.460");
    expect(formatNum(null)).toBe("—");
    expect(formatCi([0.179, 0.882])).toBe("[0.179, 0.882]");
    expect(formatCi([null, 0.5])).toBe("—");
    expect(buildTeleopSubprotocols("ra_abc")).toEqual(["bearer.ra_abc"]);
    expect(buildTeleopSubprotocols("   ")).toBeUndefined();
  });

  it("pickDefaultWorldModel 优先非快照世界模型，actionToCanvasPoint 精确逆映射坐标", () => {
    expect(pickDefaultWorldModel([])).toBe("");
    expect(
      pickDefaultWorldModel([{ name: "wm-latent-step1000" }, { name: "wm-latent" }, { name: "wm-k1" }])
    ).toBe("wm-latent");
    expect(pickDefaultWorldModel([{ name: "wm-latent-step1000" }, { name: "wm-diff" }])).toBe("wm-diff");
    expect(pickDefaultWorldModel([{ name: "wm-step1000" }, { name: "wm-step3000" }])).toBe("wm-step3000");

    expect(actionToCanvasPoint([256, 512], 288, 288, [0, 0], [512, 512])).toEqual({ x: 144, y: 288 });
  });
});

describe("智能助手页面基础渲染", () => {
  it("渲染快捷提问与输入框", () => {
    render(<ChatPage onAuthError={() => {}} />);
    expect(screen.getByText(/平台智能助手/)).toBeTruthy();
    expect(screen.getByText(/列出当前已登记的世界模型/)).toBeTruthy();
  });
});

describe("多任务与 3D 遥操作页渲染", () => {
  it("当任务动作为 3D 时自动渲染 Z 轴高度滑块与任务切换", () => {
    render(
      <TeleopPage
        tasks={[
          {
            name: "armpush",
            frame_shape: [96, 96, 3],
            action_low: [-0.24, -0.24, 0.035],
            action_high: [0.24, 0.24, 0.16],
            control_hz: 10,
            max_steps: 150,
            label_fields: { ee_pos: 3, obj_pose: 3, goal_pos: 2 },
          },
        ]}
      />
    );
    expect(screen.getByLabelText("Z 轴高度")).toBeTruthy();
    expect(screen.getByText(/armpush（3D 动作）/)).toBeTruthy();
  });
});

describe("三种纯 SVG 图表组件渲染", () => {
  it("IntervalBarChart 渲染策略名与成功率", () => {
    const rows: LeaderboardRowOut[] = [
      { rank: 1, policy: "bc", n: 50, successes: 23, rate: 0.46, ci_low: 0.33, ci_high: 0.596, mean_max_progress: 0.833 },
      { rank: 2, policy: "random", n: 50, successes: 0, rate: 0.0, ci_low: 0.0, ci_high: 0.071, mean_max_progress: 0.11 },
    ];
    render(<IntervalBarChart rows={rows} simLabel="real" />);
    expect(screen.getByText("bc")).toBeTruthy();
    expect(screen.getByText("random")).toBeTruthy();
    expect(screen.getByText("0.460")).toBeTruthy();
  });

  it("AgreementScatterChart 与 OpenLoopLineChart 正常渲染数据点与可信视野", () => {
    const agreement: AgreementOut = {
      task: "pusht",
      suite: "main",
      worldmodel: "wm-latent",
      n_policies: 2,
      max_steps: 20,
      sim_progress_threshold: null,
      success_rate: { spearman_rho: null, ci_policy: [null, null], ci_init: [null, null], mmrv: 0, bias: 0, mae: 0 },
      max_progress: { spearman_rho: 0.63, ci_policy: [0.18, 0.88], ci_init: [-0.05, 0.72], mmrv: 0.0045, bias: 0.034, mae: 0.034 },
      points: [
        {
          policy: "bc",
          n_real: 50,
          real_rate: 0.46,
          real_ci_low: 0.33,
          real_ci_high: 0.596,
          real_max_progress: 0.833,
          n_sim: 50,
          sim_rate: 0,
          sim_ci_low: 0,
          sim_ci_high: 0.071,
          sim_max_progress: 0.172,
        },
        {
          policy: "dp",
          n_real: 50,
          real_rate: 0.2,
          real_ci_low: 0.112,
          real_ci_high: 0.33,
          real_max_progress: 0.694,
          n_sim: 50,
          sim_rate: 0,
          sim_ci_low: 0,
          sim_ci_high: 0.071,
          sim_max_progress: 0.197,
        },
      ],
    };
    render(<AgreementScatterChart agreement={agreement} metric="max_progress" />);
    expect(screen.getByText("bc")).toBeTruthy();
    expect(screen.getByText("dp")).toBeTruthy();

    const openloop: OpenLoopOut = {
      task: "pusht",
      worldmodel: "wm-latent",
      dataset: "full",
      dataset_fp: "f8ad74ac7ca9",
      split: "val",
      n_episodes: 32,
      horizon: 50,
      pixel_threshold: 0.005,
      progress_threshold: 0.1,
      trusted_horizon_pixel: 50,
      trusted_horizon_progress: 16,
      trusted_horizon: 16,
      curve: [
        {
          step: 1,
          mse: 0.0017,
          psnr: 27.66,
          copy_init_mse: 0.0016,
          copy_init_psnr: 27.96,
          copy_prev_mse: 0.0016,
          progress_mae: 0.021,
          cycle_drift: 0.012,
          state_mae: 0.08,
        },
        {
          step: 50,
          mse: 0.0046,
          psnr: 23.37,
          copy_init_mse: 0.0055,
          copy_init_psnr: 22.61,
          copy_prev_mse: 0.0009,
          progress_mae: 0.191,
          cycle_drift: 0.145,
          state_mae: 0.42,
        },
      ],
    };
    render(<OpenLoopLineChart openloop={openloop} mode="mse" />);
    expect(screen.getByText(/可信视野：50 \/ 50 步/)).toBeTruthy();
    render(<OpenLoopLineChart openloop={openloop} mode="cycle_drift" />);
    expect(screen.getByText(/开环循环一致性漂移分/)).toBeTruthy();
  });
});
