// Audio Alarm Service for Rodent Intrusion Detection
class AudioAlertService {
  constructor() {
    this.ctx = null;
    this.isMuted = false;
    this.activeOscillators = [];
    this.isAlarmRunning = false;
    this.volume = 0.85;
    this.alarmTimeout = null;
  }

  initContext() {
    // Initialize Web Audio Context
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) {
        this.ctx = new AudioCtx();
      }
    }
    if (this.ctx && this.ctx.state === 'suspended') {
      this.ctx.resume();
    }

  }

  setMuted(muted) {
    this.isMuted = muted;
    if (muted && this.isAlarmRunning) {
      this.stopAlarm();
    }
  }

  setVolume(vol) {
    this.volume = Math.max(0, Math.min(1, vol));
  }

  // Play a loud emergency alarm siren
  triggerRodentAlarm(durationSeconds = 3.0) {
    if (this.isMuted) return;

    clearTimeout(this.alarmTimeout);
    this.isAlarmRunning = true;
    this.initContext();

    try {
      if (this.ctx) {
        const now = this.ctx.currentTime;
        const osc1 = this.ctx.createOscillator();
        const osc2 = this.ctx.createOscillator();
        const gain = this.ctx.createGain();

        osc1.type = 'sawtooth';
        osc2.type = 'square';

        const wobbleRounds = Math.ceil(durationSeconds * 3);
        for (let i = 0; i < wobbleRounds; i++) {
          const t = now + (i * 0.33);
          osc1.frequency.setValueAtTime(800, t);
          osc1.frequency.linearRampToValueAtTime(1300, t + 0.16);
          osc1.frequency.linearRampToValueAtTime(800, t + 0.33);

          osc2.frequency.setValueAtTime(805, t);
          osc2.frequency.linearRampToValueAtTime(1305, t + 0.16);
          osc2.frequency.linearRampToValueAtTime(805, t + 0.33);
        }

        gain.gain.setValueAtTime(this.volume * 0.6, now);
        gain.gain.setValueAtTime(this.volume * 0.6, now + durationSeconds - 0.2);
        gain.gain.exponentialRampToValueAtTime(0.001, now + durationSeconds);

        osc1.connect(gain);
        osc2.connect(gain);
        gain.connect(this.ctx.destination);

        osc1.start(now);
        osc2.start(now);
        osc1.stop(now + durationSeconds);
        osc2.stop(now + durationSeconds);
        this.activeOscillators = [osc1, osc2];
      }
    } catch (e) {
      console.warn('Web Audio synth error:', e);
    }

    this.alarmTimeout = setTimeout(() => this.stopAlarm(), durationSeconds * 1000);
  }

  stopAlarm() {
    clearTimeout(this.alarmTimeout);
    this.alarmTimeout = null;
    try {
      this.activeOscillators.forEach((osc) => {
        try { osc.stop(); } catch (_) {}
      });
      this.activeOscillators = [];
      this.isAlarmRunning = false;
    } catch (e) {
      console.warn('Error stopping alarm:', e);
    }
  }
}

export const audioAlert = new AudioAlertService();
