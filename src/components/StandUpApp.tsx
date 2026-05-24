"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";

// ─── Types ───────────────────────────────────────────────────────────

interface PoseIssue {
  type: string;
  severity: number;
  detail: string;
}

interface PostureState {
  status: "good" | "warning" | "bad";
  issues: PoseIssue[];
  timestamp: number;
}

interface CalibrationBaseline {
  nose: { x: number; y: number; z: number };
  leftEar: { x: number; y: number };
  rightEar: { x: number; y: number };
  leftShoulder: { x: number; y: number };
  rightShoulder: { x: number; y: number };
  shoulderMid: { x: number; y: number; z: number };
  shoulderWidth: number;
  timestamp: number;
}

// ─── Constants ───────────────────────────────────────────────────────

const POSE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";

const WARNING_FRAMES = 40;
const COOLDOWN_MS = 30000;

// ─── Calibration-based Posture Detection ─────────────────────────────

function dist3D(a: {x:number;y:number;z:number}, b: {x:number;y:number;z:number}) {
  const dx = a.x - b.x, dy = a.y - b.y, dz = (a.z||0) - (b.z||0);
  return Math.sqrt(dx*dx + dy*dy + dz*dz);
}
function dist2D(a: {x:number;y:number}, b: {x:number;y:number}) {
  const dx = a.x - b.x, dy = a.y - b.y;
  return Math.sqrt(dx*dx + dy*dy);
}

function compareToCalibration(
  landmarks: { x: number; y: number; z: number; visibility: number }[],
  baseline: CalibrationBaseline,
  threshold: number
): PostureState {
  const issues: PoseIssue[] = [];
  const nose = landmarks[0];
  const le = landmarks[7], re = landmarks[8];
  const ls = landmarks[11], rs = landmarks[12];

  // All 5 key points must be visible
  const allVisible = nose.visibility > 0.5 && le.visibility > 0.5 && re.visibility > 0.5 && ls.visibility > 0.5 && rs.visibility > 0.5;
  if (!allVisible) return { status: "good", issues: [], timestamp: Date.now() };

  const refW = baseline.shoulderWidth; // reference: shoulder width = ~40cm in reality
  // threshold is in "cm equivalent"; convert to normalized coords
  const thresh = threshold * (refW / 40);

  // ── 1. Head (nose) deviation ──
  const noseDist = dist3D(nose, baseline.nose);
  if (noseDist > thresh) {
    const sev = Math.min(1, (noseDist - thresh) / thresh);
    const cm = (noseDist / refW * 40).toFixed(0);
    issues.push({ type: "头部偏移", severity: sev, detail: `头部偏离校准位置约 ${cm} cm` });
  }

  // ── 2. Shoulder midpoint deviation ──
  const curSX = (ls.x + rs.x) / 2, curSY = (ls.y + rs.y) / 2, curSZ = (ls.z + rs.z) / 2;
  const curSMid = { x: curSX, y: curSY, z: curSZ };
  const shoulderDist = dist3D(curSMid, baseline.shoulderMid);
  if (shoulderDist > thresh) {
    const sev = Math.min(1, (shoulderDist - thresh) / thresh);
    const cm = (shoulderDist / refW * 40).toFixed(0);
    issues.push({ type: "身体偏移", severity: sev, detail: `躯干偏离校准位置约 ${cm} cm` });
  }

  // ── 3. Shoulder tilt change (compare L/R shoulder y-difference to baseline) ──
  const baseTilt = baseline.rightShoulder.y - baseline.leftShoulder.y;
  const curTilt = rs.y - ls.y;
  const tiltChange = Math.abs(curTilt - baseTilt);
  if (tiltChange > thresh * 0.6) {
    const sev = Math.min(1, tiltChange / thresh);
    issues.push({ type: "肩部倾斜", severity: sev, detail: "双肩水平度偏离校准" });
  }

  // ── 4. Ear position deviation (for head tilt / shrugging) ──
  const curLE = { x: le.x, y: le.y }, curRE = { x: re.x, y: re.y };
  const earDist = (dist2D(curLE, baseline.leftEar) + dist2D(curRE, baseline.rightEar)) / 2;
  if (earDist > thresh) {
    const sev = Math.min(1, (earDist - thresh) / thresh);
    const cm = (earDist / refW * 40).toFixed(0);
    issues.push({ type: "头部倾斜", severity: sev, detail: `耳朵位置偏离校准约 ${cm} cm` });
  }

  if (issues.length === 0) return { status: "good", issues: [], timestamp: Date.now() };
  const maxSev = Math.max(...issues.map((i) => i.severity));
  return { status: maxSev > 0.7 ? "bad" : "warning", issues, timestamp: Date.now() };
}

// ─── Main Component ──────────────────────────────────────────────────

function ErrorFallback({ error }: { error: Error }) {
  return (
    <div className="min-h-screen flex items-center justify-center bg-red-50">
      <div className="bg-white rounded-2xl shadow-xl p-8 max-w-md text-center">
        <p className="text-red-500 font-bold text-lg mb-2">组件加载失败</p>
        <p className="text-gray-500 text-sm mb-4">{error.message}</p>
        <button
          onClick={() => window.location.reload()}
          className="px-4 py-2 bg-red-500 text-white rounded-xl text-sm"
        >
          刷新页面
        </button>
      </div>
    </div>
  );
}

class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; error: Error | null }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, error: null };
  }
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, error };
  }
  render() {
    if (this.state.hasError) {
      return <ErrorFallback error={this.state.error!} />;
    }
    return this.props.children;
  }
}

export default function StandUpApp() {
  console.log("[StandUp] Component rendering...");
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraMode, setCameraMode] = useState<"idle" | "ready" | "calibrated">("idle");
  const [posture, setPosture] = useState<PostureState>({ status: "good", issues: [], timestamp: Date.now() });
  const [sitMinutes, setSitMinutes] = useState(0);
  const [sitDurationSetting, setSitDurationSetting] = useState(45);
  const [alertMessage, setAlertMessage] = useState<string | null>(null);
  const [aiAdvice, setAiAdvice] = useState<string | null>(null);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [deviationThreshold, setDeviationThreshold] = useState(10);
  const [tabHidden, setTabHidden] = useState(false);
  const [notifyEnabled, setNotifyEnabled] = useState(false);

  const calibrationRef = useRef<CalibrationBaseline | null>(null);
  const sitStartTimeRef = useRef<number>(0); // absolute Date.now() when sitting started
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const poseDetectorRef = useRef<any>(null);
  const animFrameRef = useRef<number>(0);
  const badFrameCountRef = useRef(0);
  const lastAlertTimeRef = useRef(0);
  const lastPostureAlertTimeRef = useRef(0);
  const sitTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const sitAlertedRef = useRef(false);
  const lastIssuesRef = useRef("");

  // ─── Notifications & Speech ──────────────────────────────────

  const requestNotification = useCallback(async () => {
    if (!("Notification" in window)) return;
    const perm = await Notification.requestPermission();
    setNotifyEnabled(perm === "granted");
  }, []);

  const notifyUser = useCallback((text: string) => {
    // 1. Try browser notification (works in background)
    if ("Notification" in window && Notification.permission === "granted") {
      new Notification("Stand Up! 坐姿提醒", { body: text, icon: "/favicon.ico", tag: "posture", requireInteraction: true });
    }
    // 2. Also try speech (may not work in background, but try anyway)
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = "zh-CN"; u.rate = 0.9; u.pitch = 1.0;
      window.speechSynthesis.speak(u);
    }
  }, []);

  const speak = useCallback((text: string) => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = "zh-CN"; u.rate = 0.9; u.pitch = 1.0;
    window.speechSynthesis.speak(u);
  }, []);

  // ─── AI Advice ───────────────────────────────────────────────

  const fetchAdvice = useCallback(async (issues: PoseIssue[]) => {
    try {
      const res = await fetch("/api/advice", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ postureData: { issues } }) });
      const data = await res.json();
      if (data.advice) { setAiAdvice(data.advice); speak(data.advice); }
    } catch {
      const fb = "请注意调整坐姿，挺直背部，放松双肩。";
      setAiAdvice(fb); speak(fb);
    }
  }, [speak]);

  // ─── MediaPipe Init ──────────────────────────────────────────

  const initPoseDetector = useCallback(async () => {
    try {
      const { PoseLandmarker, FilesetResolver } = await import("@mediapipe/tasks-vision");
      const vision = await FilesetResolver.forVisionTasks(WASM_URL);
      const detector = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: "GPU" },
        runningMode: "VIDEO", numPoses: 1,
        minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
      });
      poseDetectorRef.current = detector;
      return true;
    } catch {
      setCameraError("姿态检测模型加载失败，请刷新页面重试。");
      return false;
    }
  }, []);

  // ─── Camera ──────────────────────────────────────────────────

  const startCamera = useCallback(async () => {
    setCameraError(null); setIsLoading(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" }, audio: false });
      if (videoRef.current) { videoRef.current.srcObject = stream; await videoRef.current.play(); }
      const ok = await initPoseDetector();
      if (ok) {
        setCameraActive(true); setCameraReady(true); setCameraMode("ready");
        sitStartTimeRef.current = Date.now();
        setSitMinutes(0); sitAlertedRef.current = false;
        requestNotification(); // ask for notification permission
      }
      else { stream.getTracks().forEach((t) => t.stop()); }
    } catch (err: any) {
      if (err.name === "NotAllowedError") setCameraError("摄像头权限被拒绝，请在浏览器设置中允许摄像头访问。");
      else if (err.name === "NotFoundError") setCameraError("未检测到摄像头设备。");
      else setCameraError("无法访问摄像头，请检查设备连接。");
    } finally { setIsLoading(false); }
  }, [initPoseDetector]);

  const stopCamera = useCallback(() => {
    if (videoRef.current?.srcObject) { const s = videoRef.current.srcObject as MediaStream; s.getTracks().forEach((t) => t.stop()); videoRef.current.srcObject = null; }
    if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
    poseDetectorRef.current = null;
    setCameraActive(false); setCameraReady(false); setCameraMode("idle");
    calibrationRef.current = null;
    setPosture({ status: "good", issues: [], timestamp: Date.now() });
    setAiAdvice(null);
  }, []);

  // ─── Calibrate Posture ───────────────────────────────────────

  const calibratePosture = useCallback(() => {
    const detector = poseDetectorRef.current;
    const video = videoRef.current;
    if (!detector || !video || video.readyState < 2) return;

    try {
      const result = detector.detectForVideo(video, performance.now());
      if (result.landmarks?.length > 0) {
        const lm = result.landmarks[0] as any[];
        const nose = lm[0], le = lm[7], re = lm[8], ls = lm[11], rs = lm[12];

        if (nose.visibility < 0.5 || le.visibility < 0.5 || re.visibility < 0.5 || ls.visibility < 0.5 || rs.visibility < 0.5) {
          setAlertMessage("请确保面部和双肩都在摄像头画面内");
          setTimeout(() => setAlertMessage(null), 3000);
          return;
        }

        const baseline: CalibrationBaseline = {
          nose: { x: nose.x, y: nose.y, z: nose.z },
          leftEar: { x: le.x, y: le.y },
          rightEar: { x: re.x, y: re.y },
          leftShoulder: { x: ls.x, y: ls.y },
          rightShoulder: { x: rs.x, y: rs.y },
          shoulderMid: {
            x: (ls.x + rs.x) / 2,
            y: (ls.y + rs.y) / 2,
            z: (ls.z + rs.z) / 2,
          },
          shoulderWidth: Math.sqrt((rs.x - ls.x) ** 2 + (rs.y - ls.y) ** 2),
          timestamp: Date.now(),
        };

        calibrationRef.current = baseline;
        setCameraMode("calibrated");
        setPosture({ status: "good", issues: [], timestamp: Date.now() });
        setAlertMessage("校准成功！正在监控坐姿...");
        setTimeout(() => setAlertMessage(null), 2500);
      }
    } catch {
      setAlertMessage("校准失败，请重试");
      setTimeout(() => setAlertMessage(null), 3000);
    }
  }, []);

  // ─── Detection Loop ──────────────────────────────────────────

  const detectPose = useCallback(() => {
    const video = videoRef.current, detector = poseDetectorRef.current, canvas = canvasRef.current;
    if (!video || !detector || !canvas || video.readyState < 2) { animFrameRef.current = requestAnimationFrame(detectPose); return; }
    const ctx = canvas.getContext("2d");
    if (!ctx) { animFrameRef.current = requestAnimationFrame(detectPose); return; }
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;

    try {
      const result = detector.detectForVideo(video, performance.now());
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (result.landmarks?.length > 0) {
        const lm = result.landmarks[0] as any[];
        const baseline = calibrationRef.current;

        let state: PostureState;
        if (baseline) {
          state = compareToCalibration(lm, baseline, deviationThreshold);
        } else {
          state = { status: "good", issues: [], timestamp: Date.now() };
        }
        setPosture(state);
        drawSkeleton(ctx, lm, canvas.width, canvas.height, state.status, baseline);

        const issueKey = state.issues.map((i) => i.type).join(",");
        if (state.status === "bad" && issueKey) {
          badFrameCountRef.current = issueKey === lastIssuesRef.current ? badFrameCountRef.current + 1 : 1;
          lastIssuesRef.current = issueKey;
          if (badFrameCountRef.current >= WARNING_FRAMES && Date.now() - lastPostureAlertTimeRef.current > COOLDOWN_MS) {
            lastPostureAlertTimeRef.current = Date.now();
            const msg = "您的坐姿出现异常，请及时调整";
            notifyUser(msg);
            setAlertMessage("坐姿异常，请及时调整");
            fetchAdvice(state.issues);
            setTimeout(() => setAlertMessage(null), 5000);
          }
        } else { badFrameCountRef.current = 0; lastIssuesRef.current = ""; }
      }
    } catch { /* ignore per-frame errors */ }
    animFrameRef.current = requestAnimationFrame(detectPose);
  }, [speak, fetchAdvice]);

  // ─── Timer (absolute-time based, survives background throttling) ──

  useEffect(() => {
    if (cameraActive) {
      sitTimerRef.current = setInterval(() => {
        const elapsed = (Date.now() - sitStartTimeRef.current) / 60000; // minutes
        setSitMinutes(elapsed);
      }, 1000);
    } else {
      if (sitTimerRef.current) { clearInterval(sitTimerRef.current); sitTimerRef.current = null; }
    }
    return () => { if (sitTimerRef.current) clearInterval(sitTimerRef.current); };
  }, [cameraActive]);

  // Timer expiry check (fires on sitMinutes update)
  useEffect(() => {
    if (cameraActive && sitMinutes >= sitDurationSetting && !sitAlertedRef.current && Date.now() - lastAlertTimeRef.current > COOLDOWN_MS) {
      sitAlertedRef.current = true; lastAlertTimeRef.current = Date.now();
      const msg = "您已久坐，请站起来活动一会儿";
      notifyUser(msg);
      setAlertMessage("久坐提醒：请站起来活动一会儿！");
      setTimeout(() => setAlertMessage(null), 5000);
    }
  }, [sitMinutes, sitDurationSetting, cameraActive, notifyUser]);

  // Backup timeout: ensures alert fires even when setInterval is throttled in background
  useEffect(() => {
    if (!cameraActive) return;
    const remaining = sitDurationSetting * 60000 - (Date.now() - sitStartTimeRef.current);
    if (remaining <= 0) return;
    const id = setTimeout(() => {
      const elapsed = (Date.now() - sitStartTimeRef.current) / 60000;
      setSitMinutes(elapsed);
    }, Math.max(remaining + 500, 1000)); // fire slightly after the expected expiry
    return () => clearTimeout(id);
  }, [cameraActive, sitDurationSetting]);

  useEffect(() => { if (cameraReady) animFrameRef.current = requestAnimationFrame(detectPose); return () => { if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current); }; }, [cameraReady, detectPose]);

  // ─── Page Visibility (detect tab hidden / restored) ──────────

  useEffect(() => {
    const handleVisibility = () => {
      const hidden = document.hidden;
      setTabHidden(hidden);
      if (hidden) {
        // Tab hidden: pose detection will pause (rAF stops), but timer keeps going (absolute time)
        console.log("[StandUp] Tab hidden, timer running in background");
      } else {
        // Tab restored: force re-check timer and posture
        if (cameraActive) {
          // Recalculate timer from absolute time
          const elapsed = (Date.now() - sitStartTimeRef.current) / 60000;
          setSitMinutes(elapsed);
        }
        console.log("[StandUp] Tab visible, resumed");
      }
    };
    document.addEventListener("visibilitychange", handleVisibility);
    return () => document.removeEventListener("visibilitychange", handleVisibility);
  }, [cameraActive]);

  useEffect(() => { return () => { stopCamera(); window.speechSynthesis?.cancel(); }; }, [stopCamera]);

  // ─── Derived ─────────────────────────────────────────────────

  const isCalibrated = cameraMode === "calibrated";
  const sitProgress = Math.min((sitMinutes / sitDurationSetting) * 100, 100);
  const sitMinutesDisplay = Math.floor(sitMinutes);
  const statusText = !isCalibrated ? "未校准" : posture.status === "good" ? "坐姿良好" : posture.status === "warning" ? "需要注意" : "坐姿异常";
  const ringColor = sitProgress > 80 ? "#FB923C" : sitProgress > 50 ? "#FBBF24" : "#34D399";

  // ─── Render ──────────────────────────────────────────────────

  return (
    <ErrorBoundary>
    <div className="min-h-screen flex flex-col relative overflow-hidden" style={{ background: "#FBFBF9" }}>
      {/* Animated background blobs */}
      <div className="absolute inset-0 pointer-events-none overflow-hidden">
        <motion.div
          animate={{ x: [0, 30, -20, 0], y: [0, -40, 20, 0], scale: [1, 1.1, 0.95, 1] }}
          transition={{ duration: 20, repeat: Infinity, ease: "easeInOut" }}
          className="absolute -top-40 -right-40 w-[600px] h-[600px] rounded-full opacity-30"
          style={{ background: "radial-gradient(circle, #D1FAE5 0%, transparent 70%)" }}
        />
        <motion.div
          animate={{ x: [0, -25, 15, 0], y: [0, 45, -30, 0], scale: [1, 0.95, 1.08, 1] }}
          transition={{ duration: 18, repeat: Infinity, ease: "easeInOut", delay: 3 }}
          className="absolute -bottom-20 -left-32 w-[500px] h-[500px] rounded-full opacity-25"
          style={{ background: "radial-gradient(circle, #FEF3C7 0%, transparent 70%)" }}
        />
        <motion.div
          animate={{ x: [0, 20, -35, 0], y: [0, -30, 15, 0], scale: [1, 1.05, 0.9, 1] }}
          transition={{ duration: 22, repeat: Infinity, ease: "easeInOut", delay: 7 }}
          className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[400px] h-[400px] rounded-full opacity-20"
          style={{ background: "radial-gradient(circle, #FEE2E2 0%, transparent 70%)" }}
        />
      </div>

      {/* Header */}
      <header className="relative z-10 px-6 md:px-10 py-5 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <motion.div
            initial={{ rotate: -12, scale: 0.8 }}
            animate={{ rotate: 0, scale: 1 }}
            transition={{ type: "spring", stiffness: 200, damping: 15 }}
            className="w-10 h-10 rounded-xl flex items-center justify-center text-xl"
            style={{ background: "linear-gradient(135deg, #34D399, #6EE7B7)" }}
          >
            <span className="drop-shadow-sm">↑</span>
          </motion.div>
          <div>
            <h1 className="text-xl font-bold tracking-tight" style={{ color: "#064E3B" }}>
              Stand Up!
            </h1>
            <p className="text-xs font-medium" style={{ color: "#6B7280" }}>久坐提醒 · 坐姿矫正</p>
          </div>
        </div>

        <div className="flex items-center gap-2 flex-wrap justify-end">
          {cameraActive && (
            <motion.div
              initial={{ opacity: 0, scale: 0.9 }}
              animate={{ opacity: 1, scale: 1 }}
              className="hidden sm:flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium"
              style={{
                background: !isCalibrated ? "#FEF3C7" : posture.status === "good" ? "#ECFDF5" : posture.status === "warning" ? "#FFFBEB" : "#FEF2F2",
                color: !isCalibrated ? "#92400E" : posture.status === "good" ? "#065F46" : posture.status === "warning" ? "#92400E" : "#991B1B",
              }}
            >
              <span
                className="w-1.5 h-1.5 rounded-full"
                style={{
                  background: !isCalibrated ? "#FBBF24" : posture.status === "good" ? "#34D399" : posture.status === "warning" ? "#FBBF24" : "#F87171",
                  animation: posture.status !== "good" || !isCalibrated ? "pulse 1.5s infinite" : "none",
                }}
              />
              {statusText}
            </motion.div>
          )}

          {cameraActive && !isCalibrated && (
            <button
              onClick={calibratePosture}
              className="px-4 py-2.5 rounded-2xl text-white font-semibold text-sm shadow-lg transition-all duration-200 flex items-center gap-2 hover:scale-[1.02] active:scale-[0.98]"
              style={{
                background: "linear-gradient(135deg, #6366F1, #8B5CF6)",
                boxShadow: "0 4px 20px rgba(99, 102, 241, 0.35)",
                cursor: "pointer",
              }}
            >
              <TargetIcon /> 校准坐姿
            </button>
          )}

          {!cameraActive ? (
            <button
              onClick={() => {
                console.log("[StandUp] Start button clicked");
                startCamera();
              }}
              disabled={isLoading}
              className="relative px-5 py-2.5 rounded-2xl text-white font-semibold text-sm shadow-lg disabled:opacity-60 transition-all duration-200 flex items-center gap-2 hover:scale-[1.02] active:scale-[0.98]"
              style={{
                background: "linear-gradient(135deg, #34D399, #10B981)",
                boxShadow: "0 4px 20px rgba(16, 185, 129, 0.35)",
                cursor: isLoading ? "not-allowed" : "pointer",
              }}
            >
              {isLoading ? (
                <><Spinner /> 初始化中...</>
              ) : (
                <><CameraIcon /> 开启检测</>
              )}
            </button>
          ) : (
            <button
              onClick={() => {
                console.log("[StandUp] Stop button clicked");
                stopCamera();
              }}
              className="px-5 py-2.5 rounded-2xl text-white font-semibold text-sm shadow-lg transition-all duration-200 flex items-center gap-2 hover:scale-[1.02] active:scale-[0.98]"
              style={{
                background: "linear-gradient(135deg, #FB7185, #F43F5E)",
                boxShadow: "0 4px 20px rgba(244, 63, 94, 0.35)",
                cursor: "pointer",
              }}
            >
              <StopIcon /> 关闭检测
            </button>
          )}
        </div>
      </header>

      {/* Main Content */}
      <main className="relative z-10 flex-1 px-4 md:px-10 pb-10 max-w-7xl mx-auto w-full flex flex-col lg:flex-row gap-6">
        {/* Camera Card */}
        <div className="flex-1 min-w-0">
          <motion.div
            layout
            className="relative rounded-[28px] overflow-hidden shadow-2xl"
            style={{ background: "#1E293B", boxShadow: "0 25px 60px rgba(0,0,0,0.12), 0 8px 20px rgba(0,0,0,0.06)" }}
          >
            <div className="relative aspect-video">
              {/* Idle state */}
              {!cameraActive && !isLoading && !cameraError && (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-5" style={{ background: "#1E293B" }}>
                  <motion.div
                    animate={{ y: [0, -10, 0] }}
                    transition={{ repeat: Infinity, duration: 2.5, ease: "easeInOut" }}
                    className="w-20 h-20 rounded-3xl flex items-center justify-center"
                    style={{ background: "rgba(255,255,255,0.06)" }}
                  >
                    <svg className="w-10 h-10 opacity-40" fill="none" viewBox="0 0 24 24" stroke="white" strokeWidth={1.2}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
                    </svg>
                  </motion.div>
                  <div className="text-center">
                    <p className="text-white/80 font-medium text-base">点击"开启检测"启动摄像头</p>
                    <p className="text-white/30 text-sm mt-1.5">所有检测纯本地运行，画面不会上传</p>
                  </div>
                </div>
              )}

              {/* Tab hidden warning */}
              {tabHidden && isCalibrated && (
                <motion.div
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  className="absolute inset-0 flex flex-col items-center justify-center gap-3 z-20 pointer-events-none"
                  style={{ background: "rgba(30,41,59,0.7)" }}
                >
                  <span className="text-3xl">👁️</span>
                  <p className="text-white/80 text-sm font-medium">浏览器已最小化或切换到后台</p>
                  <p className="text-white/40 text-xs">坐姿检测暂停 · 计时器仍在运行 · 到时间会通过通知提醒</p>
                </motion.div>
              )}

              {/* Calibration prompt */}
              {cameraReady && !isCalibrated && !isLoading && !tabHidden && (
                <motion.div
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  className="absolute inset-0 flex flex-col items-center justify-center gap-4 z-20 pointer-events-none"
                  style={{ background: "rgba(30,41,59,0.6)" }}
                >
                  <div className="text-center px-8">
                    <p className="text-white text-lg font-bold mb-2">调整到标准坐姿</p>
                    <p className="text-white/70 text-sm">请挺直背部、放松双肩，确保面部和上半身都在画面内</p>
                    <p className="text-white/50 text-xs mt-2">调整好后点击上方"校准坐姿"按钮</p>
                  </div>
                </motion.div>
              )}

              {/* Loading */}
              {isLoading && (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-4" style={{ background: "#1E293B" }}>
                  <Spinner large />
                  <p className="text-white/60 text-sm">正在加载姿态检测模型...</p>
                </div>
              )}

              {/* Error */}
              {cameraError && (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 p-8 text-center" style={{ background: "#1E293B" }}>
                  <span className="text-4xl">⚠️</span>
                  <p className="text-red-300 text-sm max-w-xs">{cameraError}</p>
                  <button onClick={startCamera} className="px-5 py-2 rounded-xl bg-white/15 hover:bg-white/25 text-white text-sm transition-colors">重试</button>
                </div>
              )}

              <video ref={videoRef} className="absolute inset-0 w-full h-full object-cover" playsInline muted />
              <canvas ref={canvasRef} className="absolute inset-0 w-full h-full object-cover" />

              {/* Status badge */}
              {cameraReady && (
                <motion.div
                  initial={{ opacity: 0, y: -8 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="absolute top-4 right-4 px-3.5 py-2 rounded-2xl text-white text-xs font-semibold backdrop-blur-md flex items-center gap-2"
                  style={{
                    background: posture.status === "good" ? "rgba(52,211,153,0.85)" : posture.status === "warning" ? "rgba(251,191,36,0.85)" : "rgba(248,113,113,0.85)",
                  }}
                >
                  <span className="w-1.5 h-1.5 rounded-full bg-white" style={{ animation: posture.status !== "good" ? "pulse 1.5s infinite" : "none" }} />
                  {statusText}
                </motion.div>
              )}

              {/* Issue tags */}
              {cameraReady && posture.issues.length > 0 && (
                <div className="absolute bottom-4 left-4 flex flex-wrap gap-1.5">
                  {posture.issues.map((issue, i) => (
                    <motion.span
                      key={issue.type + i}
                      initial={{ opacity: 0, y: 8, scale: 0.9 }}
                      animate={{ opacity: 1, y: 0, scale: 1 }}
                      className="px-2.5 py-1 rounded-xl text-xs font-semibold backdrop-blur-md"
                      style={{
                        background: issue.severity > 0.7 ? "rgba(254,226,226,0.92)" : "rgba(254,243,199,0.92)",
                        color: issue.severity > 0.7 ? "#991B1B" : "#92400E",
                      }}
                    >
                      {issue.type}
                    </motion.span>
                  ))}
                </div>
              )}
            </div>

            {/* AI Advice strip */}
            <AnimatePresence>
              {aiAdvice && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: "auto" }}
                  exit={{ opacity: 0, height: 0 }}
                  className="px-5 py-3.5 flex items-start gap-3"
                  style={{ background: "linear-gradient(135deg, #ECFDF5, #F0FDF4)" }}
                >
                  <span className="text-base mt-0.5">🧠</span>
                  <div>
                    <p className="text-[10px] font-semibold uppercase tracking-wider" style={{ color: "#059669" }}>AI 个性化建议</p>
                    <p className="text-sm font-medium mt-0.5" style={{ color: "#064E3B" }}>{aiAdvice}</p>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </motion.div>
        </div>

        {/* Right Sidebar */}
        <div className="w-full lg:w-[340px] flex flex-col gap-4">
          {/* Timer Card */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="rounded-[24px] p-6 shadow-xl border"
            style={{ background: "#FFFFFF", borderColor: "#F3F4F6", boxShadow: "0 10px 40px rgba(0,0,0,0.04)" }}
          >
            <div className="flex items-center justify-between mb-6">
              <h3 className="text-xs font-bold uppercase tracking-widest" style={{ color: "#9CA3AF" }}>久坐计时</h3>
              {cameraActive && (
                <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full" style={{ background: "#ECFDF5", color: "#059669" }}>
                  ● 监控中
                </span>
              )}
            </div>

            {/* Ring */}
            <div className="flex justify-center mb-5">
              <div className="relative w-[140px] h-[140px]">
                <svg className="w-full h-full -rotate-90" viewBox="0 0 100 100">
                  <circle cx="50" cy="50" r="44" fill="none" stroke="#F3F4F6" strokeWidth="6" />
                  <motion.circle
                    cx="50" cy="50" r="44" fill="none"
                    stroke={ringColor} strokeWidth="6" strokeLinecap="round"
                    strokeDasharray={`${(sitProgress / 100) * 276.5} 276.5`}
                    initial={false}
                    animate={{ strokeDasharray: `${(sitProgress / 100) * 276.5} 276.5` }}
                    transition={{ duration: 0.6, ease: "easeOut" }}
                    style={{ filter: `drop-shadow(0 0 6px ${ringColor}44)` }}
                  />
                </svg>
                <div className="absolute inset-0 flex flex-col items-center justify-center">
                  <motion.span
                    key={sitMinutesDisplay}
                    initial={{ scale: 1.15, opacity: 0 }}
                    animate={{ scale: 1, opacity: 1 }}
                    className="text-[42px] font-bold tabular-nums leading-none"
                    style={{ color: "#1F2937", fontFamily: "var(--font-geist-mono)" }}
                  >
                    {sitMinutesDisplay}
                  </motion.span>
                  <span className="text-xs font-medium mt-1" style={{ color: "#9CA3AF" }}>分 钟</span>
                </div>
              </div>
            </div>

            <div className="text-center mb-4">
              <p className="text-sm" style={{ color: "#6B7280" }}>
                目标 <span className="font-bold" style={{ color: "#059669" }}>{sitDurationSetting}</span> 分钟 · 剩余 <span className="font-bold" style={{ color: sitProgress > 80 ? "#FB923C" : "#34D399" }}>{Math.max(0, sitDurationSetting - sitMinutesDisplay)}</span> 分钟
              </p>
            </div>

            <button
              onClick={() => { sitStartTimeRef.current = Date.now(); setSitMinutes(0); sitAlertedRef.current = false; }}
              className="w-full py-2.5 rounded-xl text-sm font-semibold transition-all duration-200 hover:opacity-80"
              style={{ background: "#F9FAFB", color: "#059669" }}
            >
              重置计时器
            </button>
          </motion.div>

          {/* Settings Card */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.05 }}
            className="rounded-[24px] p-6 shadow-xl border"
            style={{ background: "#FFFFFF", borderColor: "#F3F4F6", boxShadow: "0 10px 40px rgba(0,0,0,0.04)" }}
          >
            <h3 className="text-xs font-bold uppercase tracking-widest mb-5" style={{ color: "#9CA3AF" }}>提醒间隔 & 灵敏度</h3>

            <div className="mb-5">
              <div className="flex justify-between items-center mb-2">
                <span className="text-xs font-medium" style={{ color: "#6B7280" }}>久坐提醒</span>
                <span className="text-sm font-bold" style={{ color: "#059669" }}>{sitDurationSetting} 分钟</span>
              </div>
              <input
                type="range" min="5" max="120" step="5"
                value={sitDurationSetting}
                onChange={(e) => { const v = parseInt(e.target.value, 10); if (v >= 5 && v <= 120) { setSitDurationSetting(v); sitAlertedRef.current = false; } }}
                className="w-full cursor-pointer"
                style={{ accentColor: "#34D399" }}
              />
              <div className="flex justify-between mt-1 text-[10px] font-medium" style={{ color: "#D1D5DB" }}>
                <span>5分</span><span>120分</span>
              </div>
            </div>

            <div>
              <div className="flex justify-between items-center mb-2">
                <span className="text-xs font-medium" style={{ color: "#6B7280" }}>偏离灵敏度</span>
                <span className="text-sm font-bold" style={{ color: "#6366F1" }}>{deviationThreshold} cm</span>
              </div>
              <input
                type="range" min="5" max="20" step="1"
                value={deviationThreshold}
                onChange={(e) => setDeviationThreshold(parseInt(e.target.value, 10))}
                className="w-full cursor-pointer"
                style={{ accentColor: "#6366F1" }}
              />
              <div className="flex justify-between mt-1 text-[10px] font-medium" style={{ color: "#D1D5DB" }}>
                <span>严格(5cm)</span><span>宽松(20cm)</span>
              </div>
            </div>
          </motion.div>

          {/* Status Card */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.1 }}
            className="rounded-[24px] p-6 shadow-xl border transition-colors duration-500"
            style={{
              background: "#FFFFFF",
              borderColor: posture.status === "good" ? "#ECFDF5" : posture.status === "warning" ? "#FEF3C7" : "#FEE2E2",
              boxShadow: "0 10px 40px rgba(0,0,0,0.04)",
            }}
          >
            <h3 className="text-xs font-bold uppercase tracking-widest mb-4" style={{ color: "#9CA3AF" }}>当前状态</h3>

            <div className="flex items-center gap-3 mb-4">
              <motion.div
                animate={posture.status !== "good" ? { scale: [1, 1.2, 1] } : {}}
                transition={{ repeat: Infinity, duration: 2 }}
                className="w-3 h-3 rounded-full"
                style={{ background: posture.status === "good" ? "#34D399" : posture.status === "warning" ? "#FBBF24" : "#F87171" }}
              />
              <span className="font-bold text-base" style={{ color: "#1F2937" }}>{statusText}</span>
            </div>

            {/* Notification permission */}
            {cameraActive && !notifyEnabled && "Notification" in window && (
              <div className="mb-3">
                <button
                  onClick={requestNotification}
                  className="w-full py-1.5 rounded-lg text-xs font-semibold transition-colors"
                  style={{ background: "#FEF3C7", color: "#92400E" }}
                >
                  开启通知权限（后台提醒必需）
                </button>
              </div>
            )}

            {/* Tab hidden indicator */}
            {tabHidden && (
              <p className="text-xs mb-3 flex items-center gap-1.5" style={{ color: "#F87171" }}>
                <span className="w-1.5 h-1.5 rounded-full bg-red-400 animate-pulse" />
                浏览器在后台，坐姿检测暂停
              </p>
            )}

            {!isCalibrated && cameraActive ? (
              <div className="text-center py-2">
                <p className="text-sm font-medium" style={{ color: "#92400E" }}>尚未校准</p>
                <p className="text-xs mt-1" style={{ color: "#D1D5DB" }}>调整好坐姿后点击"校准坐姿"</p>
              </div>
            ) : posture.issues.length > 0 ? (
              <ul className="space-y-2">
                {posture.issues.map((issue, i) => (
                  <li key={i} className="flex items-start gap-2.5 text-sm" style={{ color: "#6B7280" }}>
                    <span className="w-1.5 h-1.5 rounded-full mt-1.5 flex-shrink-0" style={{ background: issue.severity > 0.7 ? "#F87171" : "#FBBF24" }} />
                    <span>
                      <strong style={{ color: "#374151" }}>{issue.type}</strong> — {issue.detail}
                    </span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-sm" style={{ color: "#D1D5DB" }}>
                {isCalibrated ? "一切正常，继续保持！" : cameraActive ? "开启摄像头后开始检测" : "开启摄像头后开始检测"}
              </p>
            )}
          </motion.div>
        </div>
      </main>

      {/* Alert Toast */}
      <AnimatePresence>
        {alertMessage && (
          <motion.div
            initial={{ opacity: 0, y: 40, scale: 0.95 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 20, scale: 0.95 }}
            className="fixed bottom-8 left-1/2 -translate-x-1/2 z-50"
          >
            <div
              className="px-6 py-4 rounded-2xl shadow-2xl font-semibold text-base flex items-center gap-3"
              style={{
                background: alertMessage.includes("校准成功")
                  ? "linear-gradient(135deg, #34D399, #10B981)"
                  : "linear-gradient(135deg, #F43F5E, #E11D48)",
                boxShadow: alertMessage.includes("校准成功")
                  ? "0 20px 50px rgba(16, 185, 129, 0.4)"
                  : "0 20px 50px rgba(244, 63, 94, 0.4)",
                color: "white",
              }}
            >
              <span className="text-lg">{alertMessage.includes("校准成功") ? "✅" : "🔔"}</span>
              {alertMessage}
              <button onClick={() => setAlertMessage(null)} className="ml-2 opacity-60 hover:opacity-100 transition-opacity text-sm">✕</button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Footer */}
      <footer className="relative z-10 py-5 text-center text-[11px] font-medium" style={{ color: "#D1D5DB" }}>
        所有检测纯本地运行 · 摄像头画面不会上传 · MediaPipe Pose + Web Speech API
      </footer>
    </div>
    </ErrorBoundary>
  );
}

// ─── Drawing ──────────────────────────────────────────────────────────

function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  landmarks: { x: number; y: number; z: number; visibility: number }[],
  w: number, h: number, status: "good" | "warning" | "bad",
  baseline?: CalibrationBaseline | null
) {
  const color = status === "good" ? "#34D399" : status === "warning" ? "#FBBF24" : "#F87171";
  const glow = status === "good" ? "#6EE7B7" : status === "warning" ? "#FDE68A" : "#FCA5A5";

  const connections = [[11,12],[11,23],[12,24],[23,24],[11,13],[13,15],[12,14],[14,16],[0,11],[0,12]];

  // Glow layer
  ctx.save();
  ctx.strokeStyle = glow; ctx.lineWidth = 5; ctx.lineCap = "round"; ctx.globalAlpha = 0.25;
  for (const [i, j] of connections) {
    const a = landmarks[i], b = landmarks[j];
    if (a.visibility > 0.5 && b.visibility > 0.5) { ctx.beginPath(); ctx.moveTo(a.x * w, a.y * h); ctx.lineTo(b.x * w, b.y * h); ctx.stroke(); }
  }
  ctx.restore();

  // Core lines
  ctx.save();
  ctx.strokeStyle = color; ctx.lineWidth = 2.5; ctx.lineCap = "round";
  for (const [i, j] of connections) {
    const a = landmarks[i], b = landmarks[j];
    if (a.visibility > 0.5 && b.visibility > 0.5) { ctx.beginPath(); ctx.moveTo(a.x * w, a.y * h); ctx.lineTo(b.x * w, b.y * h); ctx.stroke(); }
  }
  ctx.restore();

  // Dots
  for (const lm of landmarks) {
    if (lm.visibility > 0.5) {
      ctx.fillStyle = color; ctx.beginPath(); ctx.arc(lm.x * w, lm.y * h, 4, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#FFFFFF"; ctx.beginPath(); ctx.arc(lm.x * w, lm.y * h, 1.5, 0, Math.PI * 2); ctx.fill();
    }
  }

  // Draw calibration reference crosshairs
  if (baseline) {
    ctx.save();
    ctx.globalAlpha = 0.5;
    ctx.strokeStyle = "#A78BFA"; ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 4]);

    const refPoints = [
      { x: baseline.nose.x * w, y: baseline.nose.y * h },
      { x: baseline.shoulderMid.x * w, y: baseline.shoulderMid.y * h },
    ];

    for (const p of refPoints) {
      const s = 12;
      ctx.beginPath(); ctx.moveTo(p.x - s, p.y); ctx.lineTo(p.x + s, p.y); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(p.x, p.y - s); ctx.lineTo(p.x, p.y + s); ctx.stroke();
      ctx.beginPath(); ctx.arc(p.x, p.y, s * 0.6, 0, Math.PI * 2); ctx.stroke();
    }

    ctx.setLineDash([]);
    ctx.restore();
  }
}

// ─── Icons ────────────────────────────────────────────────────────────

function Spinner({ large }: { large?: boolean }) {
  return (
    <svg className={`animate-spin ${large ? "h-8 w-8" : "h-4 w-4"}`} viewBox="0 0 24 24" fill="none">
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
    </svg>
  );
}

function CameraIcon() {
  return (
    <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
      <path strokeLinecap="round" strokeLinejoin="round" d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
    </svg>
  );
}

function StopIcon() {
  return (
    <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
      <rect x="6" y="6" width="12" height="12" rx="1" />
    </svg>
  );
}

function TargetIcon() {
  return (
    <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
      <circle cx="12" cy="12" r="9" />
      <circle cx="12" cy="12" r="4" />
      <circle cx="12" cy="12" r="1" fill="currentColor" />
    </svg>
  );
}