/**
 * 3-Zone Spatial Filter, Distance Tiers, Anti-Spam Cooldown, and Radar Object Finder.
 */

import {
  AREA_CRITICAL,
  AREA_NEAR,
  BOTTOM_CRITICAL,
  BOTTOM_NEAR,
  DEPTH_BBOX_PERCENTILE,
  DEPTH_CRITICAL_THRESHOLD,
  DEPTH_NEAR_THRESHOLD,
  GLOBAL_WARNING_COOLDOWN_MS,
  OBJECT_COOLDOWN_MS,
  OBSTACLE_CLASSES,
  RADAR_BEEP_MAX_MS,
  RADAR_BEEP_MIN_MS,
  RADAR_MISSING_COOLDOWN_MS,
  RADAR_VOICE_COOLDOWN_MS,
  SAFETY_INTERRUPT_COOLDOWN_MS,
  TIER_CRITICAL,
  TIER_FAR,
  TIER_LABELS_VN,
  TIER_NEAR,
  TIER_PRIORITY,
  ZONE_CENTER,
  ZONE_CENTER_END,
  ZONE_LABELS_VN,
  ZONE_LEFT,
  ZONE_LEFT_END,
  ZONE_RIGHT,
  cocoToVn,
  resolveTargetClass,
} from "./config.js";

export class SpatialFilter {
  constructor() {
    this.targetObject = "";
    this._objectCooldowns = new Map();
    this._lastGlobalWarningTs = 0;
    this._lastInterruptTs = 0;
    this._lastRadarVoiceTs = 0;
    this._lastRadarMissingTs = 0;
  }

  setTarget(objectName) {
    this.targetObject = resolveTargetClass(objectName || "");
    this._lastRadarVoiceTs = 0;
    this._lastRadarMissingTs = 0;
    return this.targetObject;
  }

  clearTarget() {
    this.setTarget("");
  }

  getTarget() {
    return this.targetObject;
  }

  process(detections, frameWidth, frameHeight, depthMap = null, nowMs = performance.now()) {
    const targetCls = this.targetObject;
    const tracked = detections.map((det) => {
      const [x1, y1, x2, y2] = det.bbox;
      const cxNorm = ((x1 + x2) * 0.5) / Math.max(1, frameWidth);
      const zone = this._classifyZone(cxNorm);
      const { tier, proximity } = this._estimateDistance(
        det.bbox,
        frameWidth,
        frameHeight,
        depthMap
      );
      const clsLower = det.className.toLowerCase();

      return {
        ...det,
        centerXNorm: cxNorm,
        zone,
        distanceTier: tier,
        proximityScore: proximity,
        isObstacle: OBSTACLE_CLASSES.has(clsLower),
        isRadarTarget: Boolean(targetCls && clsLower === targetCls),
      };
    });

    // Priority sort: CENTER + CRITICAL always first
    tracked.sort((a, b) => {
      const aCC = a.zone === ZONE_CENTER && a.distanceTier === TIER_CRITICAL ? 1 : 0;
      const bCC = b.zone === ZONE_CENTER && b.distanceTier === TIER_CRITICAL ? 1 : 0;
      if (bCC !== aCC) return bCC - aCC;
      const tierDiff = (TIER_PRIORITY[b.distanceTier] || 0) - (TIER_PRIORITY[a.distanceTier] || 0);
      if (tierDiff !== 0) return tierDiff;
      return b.proximityScore - a.proximityScore;
    });

    const result = {
      objects: tracked,
      criticalCenterObstacle: null,
      radarTargetClass: targetCls,
      radarTargetObj: null,
      safetyActions: [],
      radarBeepIntervalMs: null,
      radarBeepFreqHz: null,
    };

    // 1. Check CENTER + CRITICAL obstacle -> Safety Interrupt!
    const centerCritical = tracked.find(
      (obj) =>
        obj.isObstacle &&
        obj.zone === ZONE_CENTER &&
        obj.distanceTier === TIER_CRITICAL &&
        !obj.isRadarTarget
    );

    if (centerCritical) {
      result.criticalCenterObstacle = centerCritical;
      if (nowMs - this._lastInterruptTs >= SAFETY_INTERRUPT_COOLDOWN_MS) {
        this._lastInterruptTs = nowMs;
        this._lastGlobalWarningTs = nowMs;
        this._objectCooldowns.set(`${centerCritical.className}|${centerCritical.zone}`, nowMs);
        result.safetyActions.push({
          kind: "SAFETY_INTERRUPT",
          urgent: true,
          targetObj: centerCritical,
          messageVn: `Cảnh báo! Có ${centerCritical.vnLabel} rất gần ngay phía trước, hãy dừng lại.`,
        });
      }
    }

    // 2. Radar Mode (Object Finder)
    if (targetCls) {
      const bestTarget = tracked.find((obj) => obj.isRadarTarget);
      if (bestTarget) {
        result.radarTargetObj = bestTarget;
        const beep = this._computeRadarBeep(bestTarget);
        result.radarBeepIntervalMs = beep.intervalMs;
        result.radarBeepFreqHz = beep.freqHz;

        if (nowMs - this._lastRadarVoiceTs >= RADAR_VOICE_COOLDOWN_MS) {
          this._lastRadarVoiceTs = nowMs;
          result.safetyActions.push({
            kind: "RADAR_GUIDANCE",
            urgent: false,
            targetObj: bestTarget,
            messageVn: this._buildRadarMessage(bestTarget),
          });
        }
      } else if (nowMs - this._lastRadarMissingTs >= RADAR_MISSING_COOLDOWN_MS) {
        this._lastRadarMissingTs = nowMs;
        const vnTarget = cocoToVn(targetCls);
        result.safetyActions.push({
          kind: "RADAR_GUIDANCE",
          urgent: false,
          targetObj: null,
          messageVn: `Chưa thấy ${vnTarget}, bạn hãy xoay camera chậm sang hai bên.`,
        });
      }
      return result;
    }

    // 3. Standard Obstacle Warnings
    if (
      result.safetyActions.length === 0 &&
      nowMs - this._lastGlobalWarningTs >= GLOBAL_WARNING_COOLDOWN_MS
    ) {
      for (const obj of tracked) {
        if (!obj.isObstacle || obj.distanceTier === TIER_FAR) continue;
        const key = `${obj.className}|${obj.zone}`;
        const lastSeen = this._objectCooldowns.get(key) || 0;
        if (nowMs - lastSeen < OBJECT_COOLDOWN_MS) continue;

        this._objectCooldowns.set(key, nowMs);
        this._lastGlobalWarningTs = nowMs;

        const zoneVn = ZONE_LABELS_VN[obj.zone] || "phía trước";
        const tierVn = TIER_LABELS_VN[obj.distanceTier] || "gần";
        result.safetyActions.push({
          kind: "OBSTACLE_WARNING",
          urgent: obj.distanceTier === TIER_CRITICAL,
          targetObj: obj,
          messageVn: `Chú ý, có ${obj.vnLabel} ở ${zoneVn}, khoảng cách ${tierVn}.`,
        });
        break;
      }
    }

    return result;
  }

  _classifyZone(cxNorm) {
    if (cxNorm < ZONE_LEFT_END) return ZONE_LEFT;
    if (cxNorm < ZONE_CENTER_END) return ZONE_CENTER;
    return ZONE_RIGHT;
  }

  _estimateDistance(bbox, frameW, frameH, depthMap = null) {
    const [x1, y1, x2, y2] = bbox;

    // Preferred path: Depth Anything V2 normalized inverse depth inside inner 60% of bbox
    if (depthMap && depthMap.data && depthMap.width > 0 && depthMap.height > 0) {
      const sx = depthMap.width / Math.max(1, frameW);
      const sy = depthMap.height / Math.max(1, frameH);
      const bw = x2 - x1;
      const bh = y2 - y1;

      const rx1 = Math.max(0, Math.min(depthMap.width - 1, Math.floor((x1 + bw * 0.2) * sx)));
      const ry1 = Math.max(0, Math.min(depthMap.height - 1, Math.floor((y1 + bh * 0.2) * sy)));
      const rx2 = Math.max(rx1 + 1, Math.min(depthMap.width, Math.ceil((x2 - bw * 0.2) * sx)));
      const ry2 = Math.max(ry1 + 1, Math.min(depthMap.height, Math.ceil((y2 - bh * 0.2) * sy)));

      const samples = [];
      for (let y = ry1; y < ry2; y += 2) {
        const rowOffset = y * depthMap.width;
        for (let x = rx1; x < rx2; x += 2) {
          samples.push(depthMap.data[rowOffset + x]);
        }
      }

      if (samples.length > 0) {
        samples.sort((a, b) => a - b);
        const idx = Math.min(
          samples.length - 1,
          Math.floor((DEPTH_BBOX_PERCENTILE / 100) * samples.length)
        );
        const prox = samples[idx];
        if (prox >= DEPTH_CRITICAL_THRESHOLD) {
          return { tier: TIER_CRITICAL, proximity: prox };
        }
        if (prox >= DEPTH_NEAR_THRESHOLD) {
          return { tier: TIER_NEAR, proximity: prox };
        }
        return { tier: TIER_FAR, proximity: prox };
      }
    }

    // Fallback geometric heuristic while Depth Anything V2 is loading
    const areaRatio = ((x2 - x1) * (y2 - y1)) / Math.max(1, frameW * frameH);
    const bottomNorm = y2 / Math.max(1, frameH);

    const areaScore = Math.min(1, areaRatio / Math.max(1e-6, AREA_CRITICAL));
    const bottomScore = Math.max(0, Math.min(1, (bottomNorm - 0.35) / 0.55));
    const proximity = 0.6 * areaScore + 0.4 * bottomScore;

    if (areaRatio >= AREA_CRITICAL || (bottomNorm >= BOTTOM_CRITICAL && areaRatio >= AREA_NEAR)) {
      return { tier: TIER_CRITICAL, proximity: Math.max(proximity, 0.76) };
    }
    if (areaRatio >= AREA_NEAR || bottomNorm >= BOTTOM_NEAR) {
      return { tier: TIER_NEAR, proximity: Math.max(Math.min(proximity, 0.74), 0.45) };
    }
    return { tier: TIER_FAR, proximity: Math.min(proximity, 0.44) };
  }

  _computeRadarBeep(obj) {
    const centerAlign = Math.max(0, 1 - Math.abs(obj.centerXNorm - 0.5) * 2);
    const closeness = Math.max(0, Math.min(1, obj.proximityScore));
    const combined = 0.55 * closeness + 0.45 * centerAlign;

    const intervalMs = Math.round(
      RADAR_BEEP_MAX_MS - combined * (RADAR_BEEP_MAX_MS - RADAR_BEEP_MIN_MS)
    );
    const freqHz = Math.round(580 + combined * 820);
    return { intervalMs, freqHz };
  }

  _buildRadarMessage(obj) {
    const label = obj.vnLabel.charAt(0).toUpperCase() + obj.vnLabel.slice(1);
    const zoneVn = ZONE_LABELS_VN[obj.zone] || "phía trước";
    const tierVn = TIER_LABELS_VN[obj.distanceTier] || "gần";

    if (obj.zone === ZONE_CENTER && obj.distanceTier === TIER_CRITICAL) {
      return `${label} đang ở ngay trước mặt, rất gần, bạn có thể với lấy.`;
    }
    if (obj.zone === ZONE_LEFT) {
      return `${label} ở ${zoneVn}, ${tierVn}, hãy xoay nhẹ sang trái.`;
    }
    if (obj.zone === ZONE_RIGHT) {
      return `${label} ở ${zoneVn}, ${tierVn}, hãy xoay nhẹ sang phải.`;
    }
    return `${label} ở ${zoneVn}, khoảng cách ${tierVn}, hãy tiến tới chậm.`;
  }
}
