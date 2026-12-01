import React, { useState, useEffect, useRef } from 'react';
import {
  Flame,
  Zap,
  Volume2,
  AlertTriangle,
  Wifi,
  WifiOff,
  Briefcase,
  ShieldCheck,
  GraduationCap,
  Loader2,
  AudioWaveform,
  Sparkles,
  Map,
  MessageSquare,
  Layers,
  ChevronLeft,
  Globe,
  Award,
  RotateCcw,
  CheckCircle2,
  XCircle,
  ArrowRight,
  Lock,
  Check,
  Play,
  ChevronRight,
  Key,
  EyeOff,
  Eye,
  Info,
  Mic,
  Send,
  Trash2,
  User,
  LogOut,
  UserPlus,
  LogIn,
  Target,
  Mail,
  Phone,
  Code2,
  HeartHandshake,
  Copy,
  MessageCircle
} from 'lucide-react';

// Safe storage helpers that work even inside sandboxed iframes
const safeStorage = {
  get(key) {
    try {
      return window.localStorage?.getItem(key) || window.sessionStorage?.getItem(key) || '';
    } catch {
      return '';
    }
  },
  set(key, val) {
    try {
      window.localStorage?.setItem(key, val);
    } catch {}
    try {
      window.sessionStorage?.setItem(key, val);
    } catch {}
  },
  remove(key) {
    try {
      window.localStorage?.removeItem(key);
    } catch {}
    try {
      window.sessionStorage?.removeItem(key);
    } catch {}
  }
};

// ============================================================================
// 0. AUDIO HELPERS: PCM TO WAV CONVERTER FOR GEMINI STUDIO TTS & TEXT CLEANER
// ============================================================================
function cleanRussianForSpeech(text) {
  if (!text) return '';
  return text
    .replace(/\u0301/g, '') // Remove combining acute stress marks (e.g. молоко́ -> молоко)
    .replace(/\[[^\]]*\]/g, '') // Remove phonetic transcriptions like [малако]
    .replace(/\([^)]*\)/g, '') // Remove parenthetical notes like (м.р.) or (Kirish)
    .replace(/\s+/g, ' ')
    .trim();
}

function extractJsonObject(rawText) {
  if (!rawText || typeof rawText !== 'string') return null;
  const cleaned = rawText.replace(/```json\s*/gi, '').replace(/```\s*/g, '').trim();
  try {
    return JSON.parse(cleaned);
  } catch {}
  const firstBrace = cleaned.indexOf('{');
  const lastBrace = cleaned.lastIndexOf('}');
  if (firstBrace !== -1 && lastBrace !== -1 && lastBrace > firstBrace) {
    const candidate = cleaned.slice(firstBrace, lastBrace + 1);
    try {
      return JSON.parse(candidate);
    } catch {}
  }
  return null;
}

function extractGeminiReplyText(data) {
  const parts = data?.candidates?.[0]?.content?.parts || [];
  const answerParts = parts.filter((p) => !p.thought && typeof p.text === 'string');
  if (answerParts.length > 0) {
    return answerParts.map((p) => p.text).join('').trim();
  }
  const fallbackPart = parts.find((p) => typeof p.text === 'string');
  return fallbackPart?.text?.trim() || '';
}

const GEMINI_FALLBACK_MODELS = [
  'gemini-3-flash-preview',
  'gemini-3.5-flash-lite',
  'gemini-2.5-flash-lite',
  'gemini-2.5-flash',
  'gemini-3.8-flash'
];

function getExhaustedModelsMap() {
  try {
    const raw = safeStorage.get('ustozrus_exhausted_models');
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    const now = Date.now();
    const valid = {};
    Object.entries(parsed).forEach(([model, ts]) => {
      if (typeof ts === 'number' && now - ts < 60 * 60 * 1000) {
        valid[model] = ts;
      }
    });
    return valid;
  } catch {
    return {};
  }
}

function markModelExhausted(model) {
  const current = getExhaustedModelsMap();
  current[model] = Date.now();
  safeStorage.set('ustozrus_exhausted_models', JSON.stringify(current));
}

async function fetchGeminiWithModelFallback({ effectiveKey, bodyPayload, signal }) {
  const exhausted = getExhaustedModelsMap();
  const availableModels = GEMINI_FALLBACK_MODELS.filter((m) => !exhausted[m]);
  const modelsToTry =
    availableModels.length > 0 ? availableModels : GEMINI_FALLBACK_MODELS;

  let lastError = null;
  let sawQuotaLimit = false;
  let sawServiceUnavailable = false;

  for (const modelName of modelsToTry) {
    if (signal?.aborted) {
      const abortErr = new Error('Aborted');
      abortErr.name = 'AbortError';
      throw abortErr;
    }

    const url = `https://generativelanguage.googleapis.com/v1beta/models/${modelName}:generateContent?key=${encodeURIComponent(effectiveKey)}`;
    const res = await fetch(url, {
      method: 'POST',
      signal,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(bodyPayload)
    });

    if (res.ok) {
      return await res.json();
    }

    let errDetail = `HTTP ${res.status}`;
    try {
      const errJson = await res.json();
      if (errJson?.error?.message) {
        errDetail = `HTTP ${res.status}: ${errJson.error.message}`;
      }
    } catch {}

    // If model hit daily/minute quota (429) or is unavailable (404), mark exhausted & switch model
    if (res.status === 429 || res.status === 404) {
      if (res.status === 429) sawQuotaLimit = true;
      markModelExhausted(modelName);
      lastError = new Error(errDetail);
      continue;
    }

    // If model is temporarily overloaded (503/500/502/504), immediately try the next fallback model
    if (res.status === 503 || res.status === 500 || res.status === 502 || res.status === 504) {
      sawServiceUnavailable = true;
      lastError = new Error(errDetail);
      continue;
    }

    throw new Error(errDetail);
  }

  const finalError = lastError || new Error('Gemini API temporarily unavailable');
  if (sawQuotaLimit) {
    finalError.code = 'QUOTA_EXCEEDED';
  } else if (sawServiceUnavailable) {
    finalError.code = 'SERVICE_UNAVAILABLE';
  }
  throw finalError;
}

function buildLocalTutorReply(trimmed, lang, fallbackReason = '') {
  const cleanLetters = trimmed.replace(/[^а-яА-ЯёЁa-zA-ZўқғҳҷӣӯЎҚҒҲҶӢӮ]/g, '');
  const hasCyrillic = /[а-яА-ЯёЁ]/.test(trimmed);
  const isUnclearShort =
    cleanLetters.length < 4 ||
    (!trimmed.includes(' ') &&
      cleanLetters.length <= 4 &&
      !['да', 'нет', 'привет', 'салом', 'хорошо', 'спасибо'].includes(trimmed.toLowerCase()));

  const quotaSuffix =
    fallbackReason === 'QUOTA_EXCEEDED'
      ? {
          uz_lat: ' [Eslatma: Gemini API kunlik bepul limiti tugadi, Ustoz AI avtonom rejimda ishlamoqda].',
          uz_cyr: ' [Эслатма: Gemini API кунлик бепул лимити тугади, Устоз AI автоном режимда ишламоқда].',
          tj: ' [Эзоҳ: Лимити рӯзонаи ройгони Gemini API тамом шуд, Устод AI дар режими автономӣ кор мекунад].'
        }[lang]
      : fallbackReason === 'SERVICE_UNAVAILABLE'
      ? {
          uz_lat: ' [Eslatma: Google Gemini serveri hozir band (503), Ustoz AI avtonom rejimda javob berdi].',
          uz_cyr: ' [Эслатма: Google Gemini сервери ҳозир банд (503), Устоз AI автоном режимда жавоб берди].',
          tj: ' [Эзоҳ: Сервери Google Gemini ҳоло банд аст (503), Устод AI дар режими автономӣ ҷавоб дод].'
        }[lang]
      : '';

  if (!hasCyrillic) {
    return {
      russianReply: `Пожалуйста, постарайтесь написать «${trimmed}» русскими буквами (кириллицей), чтобы мы могли потренировать правописание!`,
      translation: {
        uz_lat: `Iltimos, yozishni mashq qilishimiz uchun «${trimmed}» gapini rus (kirill) harflari bilan yozishga harakat qiling!`,
        uz_cyr: `Илтимос, ёзишни машқ қилишимиз учун «${trimmed}» гапини рус ҳарфлари билан ёзинг!`,
        tj: `Лутфан, барои машқи имло «${trimmed}»-ро бо ҳарфҳои русӣ нависед!`
      }[lang],
      hasMistakes: true,
      correctionExplanation:
        {
          uz_lat: 'Siz lotin alifbosida yozdingiz. Rus klaviaturasini yoqing va kirill alifbosida javob bering.',
          uz_cyr: 'Сиз лотин алифбосида ёздингиз. Рус клавиатурасини ёқинг.',
          tj: 'Шумо бо ҳарфҳои лотинӣ навиштед. Клавиатураи русиро фаъол кунед.'
        }[lang] + quotaSuffix
    };
  }

  const lower = trimmed.toLowerCase();
  if (lower.includes('моя паспорт') || lower.includes('мой работа') || lower.includes('я работать')) {
    const correction = lower.includes('моя паспорт')
      ? {
          uz_lat: 'Xato: «Моя паспорт» ❌ → Toʻgʻri: «Мой паспорт» ✅ («паспорт» — erkak jinsi).',
          uz_cyr: 'Хато: «Моя паспорт» ❌ → Тўғри: «Мой паспорт» ✅ («паспорт» — эркак жинси).',
          tj: 'Хато: «Моя паспорт» ❌ → Дуруст: «Мой паспорт» ✅ («паспорт» — ҷинси мардона).'
        }[lang]
      : lower.includes('мой работа')
      ? {
          uz_lat: 'Xato: «Мой работа» ❌ → Toʻgʻri: «Моя работа» ✅ («работа» -а bilan tugaydi — ayol jinsi).',
          uz_cyr: 'Хато: «Мой работа» ❌ → Тўғри: «Моя работа» ✅ («работа» -а билан тугайди — аёл жинси).',
          tj: 'Хато: «Мой работа» ❌ → Дуруст: «Моя работа» ✅ («работа» бо -а тамом мешавад — ҷинси занона).'
        }[lang]
      : {
          uz_lat: 'Xato: «Я работать» ❌ → Toʻgʻri: «Я работаю» ✅ (Hozirgi zamon, 1-shaxs).',
          uz_cyr: 'Хато: «Я работать» ❌ → Тўғри: «Я работаю» ✅ (Ҳозирги замон, 1-шахс).',
          tj: 'Хато: «Я работать» ❌ → Дуруст: «Я работаю» ✅ (Замони ҳозира, шахси 1-ум).'
        }[lang];

    return {
      russianReply: `Понятно! Вы написали: «${trimmed}». А какие у вас есть документы или опыт?`,
      translation: {
        uz_lat: `Tushunarli! Siz «${trimmed}» deb yozdingiz. Qanday hujjatlaringiz yoki tajribangiz bor?`,
        uz_cyr: `Тушунарли! Сиз «${trimmed}» деб ёздингиз. Қандай ҳужжатларингиз ёки тажрибангиз бор?`,
        tj: `Фаҳмо! Шумо «${trimmed}» навиштед. Кадом ҳуҷҷатҳо ё таҷриба доред?`
      }[lang],
      hasMistakes: true,
      correctionExplanation: correction + quotaSuffix
    };
  }

  return {
    russianReply: `Хорошо, я понял вас («${trimmed}»). Уточните, пожалуйста, на какой срок или график вы рассчитываете?`,
    translation: {
      uz_lat: `Yaxshi, sizni tushundim («${trimmed}»). Iltimos, qancha muddat yoki qanday ish grafigini moʻljallayapsiz?`,
      uz_cyr: `Яхши, сизни тушундим («${trimmed}»). Илтимос, қанча муддат ёки қандай графикни мўлжаллаяпсиз?`,
      tj: `Хуб, шуморо фаҳмидам («${trimmed}»). Лутфан, ба кадом муддат ё реҷаи корӣ умед доред?`
    }[lang],
    hasMistakes: false,
    correctionExplanation:
      {
        uz_lat: 'Gap tuzilishi toʻgʻri va tushunarli!',
        uz_cyr: 'Гап тузилиши тўғри ва тушунарли!',
        tj: 'Сохти ҷумла дуруст ва фаҳмо аст!'
      }[lang] + quotaSuffix
  };
}

function base64ToArrayBuffer(base64) {
  const binaryString = atob(base64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes.buffer;
}

function pcmToWav(pcm16, sampleRate = 24000) {
  const numChannels = 1;
  const bytesPerSample = 2;
  const blockAlign = numChannels * bytesPerSample;
  const byteRate = sampleRate * blockAlign;
  const dataSize = pcm16.length * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeString = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeString(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true);
  writeString(36, 'data');
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < pcm16.length; i++, offset += 2) {
    view.setInt16(offset, pcm16[i], true);
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

// ============================================================================
// 1. LOCALIZATION DICTIONARY (UZBEK LATIN, UZBEK CYRILLIC, TAJIK CYRILLIC)
// ============================================================================
const I18N = {
  uz_lat: {
    langName: "Oʻzbekcha (Lotin)",
    tagline: "Rus tilini 0 dan C1 gacha oʻrganing",
    tabs: {
      roadmap: "Oʻquv xaritasi",
      tutor: "Ustoz AI (Suhbat)",
      bridge: "Til koʻprigi & Lugʻat",
    },
    stats: {
      streak: "kun",
      xp: "XP",
      casesToggle: "Kelishik ranglari (Падежи)",
      casesHint: "Ot va sifatlarni kelishiklar boʻyicha ranglash"
    },
    roadmap: {
      title: "A0 dan C1 gacha taʼlim yoʻli",
      subtitle: "Oʻzbek va tojik tillarida soʻzlashuvchilar uchun maxsus tuzilgan dastur",
      startLesson: "Darsni boshlash",
      completed: "Tugatilgan",
      locked: "Oldingi bosqichni tugating",
      lessonsCount: "ta dars"
    },
    lesson: {
      back: "Xaritaga qaytish",
      grammarBridge: "Til koʻprigi (Rus ↔ Oʻzbek)",
      listenNormal: "Tinglash (1.0x)",
      listenSlow: "Sekin (0.65x)",
      checkAnswer: "Tekshirish",
      nextStep: "Davom etish",
      finishLesson: "Darsni yakunlash (+50 XP)",
      correct: "Barakalla! Toʻgʻri javob!",
      incorrect: "Xato! Izohga eʼtibor bering:",
      buildSentence: "Soʻzlarni bosib ruscha gap tuzing:",
      clear: "Tozalash",
      typePlaceholder: "Javobni rus tilida yozing...",
      lessonCompleteTitle: "Dars muvaffaqiyatli yakunlandi!",
      lessonCompleteSub: "Siz yangi bilimlar va tajriba ballariga ega boʻldingiz."
    },
    tutor: {
      title: "Ustoz AI — Jonli rus tili suhbatdoshi",
      subtitle: "Xato qilishdan qoʻrqmang! Ustoz AI xatolaringizni oʻzbek tilida tushuntirib beradi.",
      selectScenario: "Suhbat mavzusini tanlang:",
      apiKeyBtn: "Gemini API kaliti",
      apiKeySaved: "Gemini AI Faol ✓",
      demoModeBadge: "Demo rejim (API kalitsiz)",
      inlineKeyBanner: "Jonli AI suhbat va xatolarni aniq tahlil qilish uchun Gemini API kalitingizni kiriting:",
      apiErrorTitle: "Gemini API xatosi",
      apiKeyModalTitle: "Gemini API kalitini ulash",
      apiKeyDesc: "Jonli AI va tabiiy ruscha ovoz (Gemini TTS) uchun Google AI Studio API kalitingizni kiriting. Kalit brauzeringizda avtomatik saqlanadi.",
      saveKey: "Saqlash",
      deleteKey: "Oʻchirish",
      voiceBtn: "Ovoz sozlamalari",
      voiceModalTitle: "Rus tili ovozi sozlamalari",
      voiceGeminiLabel: "Gemini Studio AI ovozi (Eng tabiiy talaffuz)",
      voiceBrowserLabel: "Brauzer ovozi (Oflayn)",
      voiceTestBtn: "Ovozni tekshirish",
      inputPlaceholder: "Rus tilida yozing yoki mikrofondan foydalaning...",
      showTranslation: "Tarjimani koʻrsatish",
      hideTranslation: "Tarjimani yashirish",
      grammarCheck: "Xatolar tahlili (Ustoz izohi)",
      perfectSentence: "Ajoyib! Grammatik xato topilmadi."
    },
    bridge: {
      title: "Til koʻprigi: Umumiy soʻzlar va «Soxta doʻstlar»",
      subtitle: "Rus, oʻzbek va tojik tillaridagi oʻxshash soʻzlar va 6 ta rus kelishigi jadvali",
      casesTitle: "Rus tilidagi 6 ta kelishik (Падежи) ranglarda",
      wordsTitle: "Oʻxshash soʻzlar va maʼnosi oʻzgargan soʻzlar"
    },
    auth: {
      welcomeBadge: "Shaxsiy oʻquv kabineti",
      heroTitle: "Rus tilini 0 dan C1 gacha tizimli oʻrganing",
      heroSubtitle: "Ismingizni kiriting va maqsadingizni tanlang — shaxsiy oʻquv kabinetingiz darhol ochiladi (parol va telefon shart emas).",
      cardTitle: "Profil yaratish",
      nameLabel: "Ismingiz",
      namePlaceholder: "Masalan: Alisher",
      goalLabel: "Asosiy maqsadingiz",
      goals: {
        work: "Ish va Patent",
        study: "Universitet / Oʻqish",
        daily: "Kundalik muloqot",
        business: "Biznes va Karyera"
      },
      startLevelLabel: "Boshlangʻich darajangiz",
      createAccountBtn: "Oʻqishni boshlash (+50 XP)",
      errNameRequired: "Iltimos, ismingizni kiriting.",
      profileTitle: "Shaxsiy kabinet",
      logoutBtn: "Profilni oʻzgartirish / Chiqish",
      completedLessonsLabel: "Tugatilgan darslar"
    },
    footer: {
      founderBadge: "Loyiha asoschisi va muallifi",
      founderName: "Abdulkhamidov Shavkatbek Shukhratbek ugli",
      founderRole: "Muhandis, dasturchi va tizim ishlab chiquvchisi (Инженер-разработчик, программист)",
      missionText: "Oʻzbek va tojik tilida soʻzlashuvchilar uchun rus tilini 0 dan C1 gacha zamonaviy sunʼiy intellekt texnologiyalari yordamida bepul va tizimli oʻrgatish platformasi.",
      supportTitle: "Loyihani qoʻllab-quvvatlash va aloqa",
      supportDesc: "Takliflar, hamkorlik, xatolar haqida xabar berish yoki loyihani rivojlantirishga hissa qoʻshish uchun toʻgʻridan-toʻgʻri bogʻlaning:",
      copyBtn: "Nusxalash",
      copiedBtn: "Nusxa olindi ✓",
      feedbackPlaceholder: "Taklif yoki xabaringizni yozing...",
      sendFeedbackBtn: "Xabar yuborish",
      feedbackSent: "Rahmat! Xabaringiz tayyorlandi."
    }
  },
  uz_cyr: {
    langName: "Ўзбекча (Кирилл)",
    tagline: "Рус тилини 0 дан C1 гача ўрганинг",
    tabs: {
      roadmap: "Ўқув харитаси",
      tutor: "Устоз AI (Суҳбат)",
      bridge: "Тил кўприги & Луғат",
    },
    stats: {
      streak: "кун",
      xp: "XP",
      casesToggle: "Келишик ранглари (Падежи)",
      casesHint: "От ва сифатларни келишиклар бўйича ранглаш"
    },
    roadmap: {
      title: "A0 дан C1 гача таълим йўли",
      subtitle: "Ўзбек ва тожик тилларида сўзлашувчилар учун махсус тузилган дастур",
      startLesson: "Дарсни бошлаш",
      completed: "Тугатилган",
      locked: "Олдинги босқични тугатинг",
      lessonsCount: "та дарс"
    },
    lesson: {
      back: "Харитага қайтиш",
      grammarBridge: "Тил кўприги (Рус ↔ Ўзбек)",
      listenNormal: "Тинглаш (1.0x)",
      listenSlow: "Секин (0.65x)",
      checkAnswer: "Текшириш",
      nextStep: "Давом этиш",
      finishLesson: "Дарсни якунлаш (+50 XP)",
      correct: "Баракалла! Тўғри жавоб!",
      incorrect: "Хато! Изоҳга эътибор беринг:",
      buildSentence: "Сўзларни босиб русча гап тузинг:",
      clear: "Тозалаш",
      typePlaceholder: "Жавобни рус тилида ёзинг...",
      lessonCompleteTitle: "Дарс муваффақиятли якунланди!",
      lessonCompleteSub: "Сиз янги билимлар ва тажриба балларига эга бўлдингиз."
    },
    tutor: {
      title: "Устоз AI — Жонли рус тили суҳбатдоши",
      subtitle: "Хато қилишдан қўрқманг! Устоз AI хатоларингизни ўзбек тилида тушунтириб беради.",
      selectScenario: "Суҳбат мавзусини танланг:",
      apiKeyBtn: "Gemini API калити",
      apiKeySaved: "Gemini AI Фаол ✓",
      demoModeBadge: "Демо режим (API калитсиз)",
      inlineKeyBanner: "Жонли AI суҳбат ва хатоларни аниқ таҳлил қилиш учун Gemini API калитини киритинг:",
      apiErrorTitle: "Gemini API хатоси",
      apiKeyModalTitle: "Gemini API калитини улаш",
      apiKeyDesc: "Жонли AI ва табиий русча овоз (Gemini TTS) учун Google AI Studio API калитини киритинг. Калит браузерингизда автоматик сақланади.",
      saveKey: "Сақлаш",
      deleteKey: "Ўчириш",
      voiceBtn: "Овоз созламалари",
      voiceModalTitle: "Рус тили овози созламалари",
      voiceGeminiLabel: "Gemini Studio AI овози (Энг табиий талаффуз)",
      voiceBrowserLabel: "Браузер овози (Офлайн)",
      voiceTestBtn: "Овозни текшириш",
      inputPlaceholder: "Рус тилида ёзинг ёки микрофондан фойдаланинг...",
      showTranslation: "Таржимани кўрсатиш",
      hideTranslation: "Таржимани яшириш",
      grammarCheck: "Хатолар таҳлили (Устоз изоҳи)",
      perfectSentence: "Ажойиб! Грамматик хато топилмади."
    },
    bridge: {
      title: "Тил кўприги: Умумий сўзлар ва «Сохта дўстлар»",
      subtitle: "Рус, ўзбек ва тожик тилларидаги ўхшаш сўзлар ва 6 та рус келишиги жадвали",
      casesTitle: "Рус тилидаги 6 та келишик (Падежи) рангларда",
      wordsTitle: "Ўхшаш сўзлар ва маъноси ўзгарган сўзлар"
    },
    auth: {
      welcomeBadge: "Шахсий ўқув кабинети",
      heroTitle: "Рус тилини 0 дан C1 гача тизимли ўрганинг",
      heroSubtitle: "Исмингизни киритинг ва мақсадингизни танланг — шахсий ўқув кабинетингиз дарҳол очилади (парол ва телефон шарт эмас).",
      cardTitle: "Профил яратиш",
      nameLabel: "Исмингиз",
      namePlaceholder: "Масалан: Алишер",
      goalLabel: "Асосий мақсадингиз",
      goals: {
        work: "Иш ва Патент",
        study: "Университет / Ўқиш",
        daily: "Кундалик мулоқот",
        business: "Бизнес ва Карьера"
      },
      startLevelLabel: "Бошланғич даражангиз",
      createAccountBtn: "Ўқишни бошлаш (+50 XP)",
      errNameRequired: "Илтимос, исмингизни киритинг.",
      profileTitle: "Шахсий кабинет",
      logoutBtn: "Профилни ўзгартириш / Чиқиш",
      completedLessonsLabel: "Тугатилган дарслар"
    },
    footer: {
      founderBadge: "Лойиҳа асосчиси ва муаллифи",
      founderName: "Abdulkhamidov Shavkatbek Shukhratbek ugli",
      founderRole: "Муҳандис, дастурчи ва тизим ишлаб чиқувчиси (Инженер-разработчик, программист)",
      missionText: "Ўзбек ва тожик тилида сўзлашувчилар учун рус тилини 0 дан C1 гача замонавий сунъий интеллект технологиялари ёрдамида бепул ва тизимли ўргатиш платформаси.",
      supportTitle: "Лойиҳани қўллаб-қувватлаш ва алоқа",
      supportDesc: "Таклифлар, ҳамкорлик, хатолар ҳақида хабар бериш ёки лойиҳани ривожлантиришга ҳисса қўшиш учун тўғридан-тўғри боғланинг:",
      copyBtn: "Нусхалаш",
      copiedBtn: "Нусха олинди ✓",
      feedbackPlaceholder: "Таклиф ёки хабарингизни ёзинг...",
      sendFeedbackBtn: "Хабар юбориш",
      feedbackSent: "Раҳмат! Хабарингиз тайёрланди."
    }
  },
  tj: {
    langName: "Тоҷикӣ",
    tagline: "Забони русиро аз 0 то C1 омӯзед",
    tabs: {
      roadmap: "Харитаи омӯзиш",
      tutor: "Устод AI (Муошират)",
      bridge: "Пули забонҳо & Луғат",
    },
    stats: {
      streak: "рӯз",
      xp: "XP",
      casesToggle: "Рангҳои падежҳо (Падежи)",
      casesHint: "Ранг кардани исм ва сифатҳо аз рӯи падеж"
    },
    roadmap: {
      title: "Роҳи омӯзиш аз A0 то C1",
      subtitle: "Барномаи махсус барои гӯяндагони забонҳои тоҷикӣ ва ӯзбекӣ",
      startLesson: "Оғози дарс",
      completed: "Анҷомёфта",
      locked: "Марҳилаи қаблиро анҷом диҳед",
      lessonsCount: "дарс"
    },
    lesson: {
      back: "Бозгашт ба харита",
      grammarBridge: "Пули забонҳо (Русӣ ↔ Тоҷикӣ)",
      listenNormal: "Гӯш кардан (1.0x)",
      listenSlow: "Оҳиста (0.65x)",
      checkAnswer: "Санҷидан",
      nextStep: "Идома додан",
      finishLesson: "Анҷоми дарс (+50 XP)",
      correct: "Офарин! Ҷавоби дуруст!",
      incorrect: "Хато! Ба шарҳ диққат диҳед:",
      buildSentence: "Калимаҳоро пахш карда ҷумлаи русӣ созед:",
      clear: "Тоза кардан",
      typePlaceholder: "Ҷавобро ба забони русӣ нависед...",
      lessonCompleteTitle: "Дарс бо муваффақият анҷом ёфт!",
      lessonCompleteSub: "Шумо донишҳои нав ва холҳои таҷриба ба даст овардед."
    },
    tutor: {
      title: "Устод AI — Ҳамсуҳбати зиндаи забони русӣ",
      subtitle: "Аз хато кардан натарсед! Устод AI хатоҳои шуморо бо забони тоҷикӣ мефаҳмонад.",
      selectScenario: "Мавзӯи суҳбатро интихоб кунед:",
      apiKeyBtn: "Калиди Gemini API",
      apiKeySaved: "Gemini AI Фаъол ✓",
      demoModeBadge: "Режими демо (бе калиди API)",
      inlineKeyBanner: "Барои суҳбати зинда бо AI ва таҳлили дақиқи хатоҳо калиди Gemini API-ро ворид кунед:",
      apiErrorTitle: "Хатои Gemini API",
      apiKeyModalTitle: "Пайваст кардани калиди Gemini API",
      apiKeyDesc: "Барои суҳбат бо AI ва овози табиии русӣ (Gemini TTS) калиди Google AI Studio-ро ворид кунед. Калид дар браузери шумо захира мешавад.",
      saveKey: "Захира кардан",
      deleteKey: "Нест кардан",
      voiceBtn: "Танзимоти овоз",
      voiceModalTitle: "Танзимоти овози забони русӣ",
      voiceGeminiLabel: "Овози Gemini Studio AI (Талаффузи табиӣ)",
      voiceBrowserLabel: "Овози браузер (Офлайн)",
      voiceTestBtn: "Санҷиши овоз",
      inputPlaceholder: "Ба русӣ нависед ё микрофонро истифода баред...",
      showTranslation: "Нишон додани тарҷума",
      hideTranslation: "Пинҳон кардани тарҷума",
      grammarCheck: "Таҳлили хатоҳо (Шарҳи Устод)",
      perfectSentence: "Олӣ! Ягон хатои грамматикӣ ёфт нашуд."
    },
    bridge: {
      title: "Пули забонҳо: Калимаҳои муштарак ва «Дӯстони дурӯғин»",
      subtitle: "Калимаҳои монанд дар забонҳои русӣ, тоҷикӣ ва ӯзбекӣ ва ҷадвали 6 падеж",
      casesTitle: "6 падежи забони русӣ бо рангҳо",
      wordsTitle: "Калимаҳои муштарак ва калимаҳои маънояшон дигар"
    },
    auth: {
      welcomeBadge: "Кабинети шахсии омӯзишӣ",
      heroTitle: "Забони русиро аз 0 то C1 ботартиб омӯзед",
      heroSubtitle: "Номи худро ворид кунед ва ҳадафатонро интихоб намоед — кабинети шахсии шумо фавран кушода мешавад (бе парол ва телефон).",
      cardTitle: "Сохтани профил",
      nameLabel: "Номи шумо",
      namePlaceholder: "Масалан: Рустам",
      goalLabel: "Ҳадафи асосии шумо",
      goals: {
        work: "Кор ва Патент",
        study: "Донишгоҳ / Таҳсил",
        daily: "Муоширати рӯзмарра",
        business: "Тиҷорат ва Карьера"
      },
      startLevelLabel: "Сатҳи ибтидоии шумо",
      createAccountBtn: "Оғози омӯзиш (+50 XP)",
      errNameRequired: "Лутфан, номи худро ворид кунед.",
      profileTitle: "Кабинети шахсӣ",
      logoutBtn: "Иваз кардани профил / Баромадан",
      completedLessonsLabel: "Дарсҳои анҷомёфта"
    },
    footer: {
      founderBadge: "Муассис ва муаллифи лоиҳа",
      founderName: "Abdulkhamidov Shavkatbek Shukhratbek ugli",
      founderRole: "Муҳандис, таҳиягар ва барномасоз (Инженер-разработчик, программист)",
      missionText: "Платформаи муосири омӯзиши забони русӣ аз 0 то C1 бо истифода аз зеҳни сунъӣ барои гӯяндагони забонҳои тоҷикӣ ва ӯзбекӣ.",
      supportTitle: "Дастгирии лоиҳа ва тамос",
      supportDesc: "Барои пешниҳодҳо, ҳамкорӣ, гузориш дар бораи хатоҳо ё дастгирии рушди лоиҳа мустақиман дар тамос шавед:",
      copyBtn: "Нусхабардорӣ",
      copiedBtn: "Нусхабардорӣ шуд ✓",
      feedbackPlaceholder: "Пешниҳод ё паёми худро нависед...",
      sendFeedbackBtn: "Фиристодани паём",
      feedbackSent: "Ташаккур! Паёми шумо омода шуд."
    }
  }
};

// ============================================================================
// 2. COLOR-CODED RUSSIAN CASES SYSTEM (ПАДЕЖИ)
// ============================================================================
const CASE_STYLES = {
  nom: {
    nameRu: "Именительный (Кто? Что?)",
    nameUzLat: "Bosh kelishik (Kim? Nima?)",
    nameUzCyr: "Бош келишик (Ким? Нима?)",
    nameTj: "Падежи номӣ (Кӣ? Чӣ?)",
    bg: "bg-slate-200 text-slate-900 border-slate-400",
    badge: "bg-slate-600 text-white"
  },
  gen: {
    nameRu: "Родительный (Кого? Чего?)",
    nameUzLat: "Qaratqich kelishigi (Kimning? Nimaning?)",
    nameUzCyr: "Қаратқич келишиги (Кимнинг? Ниманинг?)",
    nameTj: "Падежи соҳибӣ (Аз кӣ? Аз чӣ?)",
    bg: "bg-blue-100 text-blue-900 border-blue-400",
    badge: "bg-blue-600 text-white"
  },
  dat: {
    nameRu: "Дательный (Кому? Чему?)",
    nameUzLat: "Joʻnalish kelishigi (Kimga? Nimaga?)",
    nameUzCyr: "Жўналиш келишиги (Кимга? Нимага?)",
    nameTj: "Падежи равона (Ба кӣ? Ба чӣ?)",
    bg: "bg-emerald-100 text-emerald-900 border-emerald-400",
    badge: "bg-emerald-600 text-white"
  },
  acc: {
    nameRu: "Винительный (Кого? Что?)",
    nameUzLat: "Tushum kelishigi (Kimni? Nimani?)",
    nameUzCyr: "Тушум келишиги (Кимни? Нимани?)",
    nameTj: "Падежи мафъулӣ (Киро? Чиро?)",
    bg: "bg-amber-100 text-amber-900 border-amber-400",
    badge: "bg-amber-600 text-white"
  },
  ins: {
    nameRu: "Творительный (Кем? Чем?)",
    nameUzLat: "Qurol/Birgalik (Kim bilan? Nima bilan?)",
    nameUzCyr: "Қурол/Биргалик (Ким билан? Нима билан?)",
    nameTj: "Падежи восита (Бо кӣ? Бо чӣ?)",
    bg: "bg-purple-100 text-purple-900 border-purple-400",
    badge: "bg-purple-600 text-white"
  },
  pre: {
    nameRu: "Предложный (О ком? О чём? Где?)",
    nameUzLat: "Oʻrin-payt kelishigi (Qayerda? Kim haqida?)",
    nameUzCyr: "Ўрин-пайт келишиги (Қаерда? Ким ҳақида?)",
    nameTj: "Падежи пешояндӣ (Дар куҷо? Дар бораи кӣ?)",
    bg: "bg-rose-100 text-rose-900 border-rose-400",
    badge: "bg-rose-600 text-white"
  }
};

// Helper component to render Russian words with optional color-coded cases
const CaseText = ({ tokens, showCases, lang }) => {
  if (!tokens) return null;
  return (
    <span className="inline-flex flex-wrap items-center gap-1.5 leading-relaxed">
      {tokens.map((tok, idx) => {
        if (!tok.case || !showCases) {
          return <span key={idx}>{tok.text}</span>;
        }
        const style = CASE_STYLES[tok.case];
        const caseLabel =
          lang === 'tj' ? style.nameTj : lang === 'uz_cyr' ? style.nameUzCyr : style.nameUzLat;
        return (
          <span
            key={idx}
            title={`${style.nameRu} — ${caseLabel}`}
            className={`px-1.5 py-0.5 rounded-md border-b-2 font-semibold cursor-help transition-all ${style.bg}`}
          >
            {tok.text}
          </span>
        );
      })}
    </span>
  );
};

// ============================================================================
// 3. FULL CURRICULUM DATABASE (A0 FULL + A1 GENDER/CASES + ROADMAP A2-C1)
// ============================================================================
const CURRICULUM_STAGES = [
  {
    id: 'A0',
    level: 'A0',
    unlocked: true,
    color: 'from-indigo-600 to-blue-600',
    title: {
      uz_lat: "A0: Kirill alifbosi va fonetika",
      uz_cyr: "A0: Кирилл алифбоси ва фонетика",
      tj: "A0: Алифбои кириллӣ ва фонетика"
    },
    desc: {
      uz_lat: "Lotin alifbosidan kirillga oʻtish, aldamchi harflar (В, Н, Р, С), Ъ/Ь belgilari va urgʻu qoidalari.",
      uz_cyr: "Алдамчи ҳарфлар (В, Н, Р, С), Ъ/Ь белгилари ва урғу қоидалари.",
      tj: "Ҳарфҳои фиребанда (В, Н, Р, С), аломатҳои Ъ/Ь ва қоидаҳои зада (ударение)."
    },
    lessons: [
      {
        id: 'a0-1',
        xp: 50,
        title: {
          uz_lat: "1-dars: «Aldamchi» harflar (В, Н, Р, С, У, Х)",
          uz_cyr: "1-дарс: «Алдамчи» ҳарфлар (В, Н, Р, С, У, Х)",
          tj: "Дарси 1: Ҳарфҳои «фиребанда» (В, Н, Р, С, У, Х)"
        },
        grammarBridge: {
          uz_lat: "Diqqat! Lotin alifbosida koʻrgan harflaringiz rus tilida boshqacha oʻqiladi: ruscha «В» = V (B emas!), «Н» = N (H emas!), «Р» = R (P emas!), «С» = S (C emas!), «У» = U (Y emas!), «Х» = X (H emas!).",
          uz_cyr: "Диққат! Ўзбек ва рус кирилл алифбоси ўхшаш, лекин рус тилида «Ҳ, Ў, Қ, Ғ» ҳарфлари йўқ. «Х» ҳарфи ўзбекча «Х» (хона) каби қаттиқ ўқилади.",
          tj: "Диққат! Алифбои тоҷикӣ ва русӣ ба ҳам монанданд, аммо дар русӣ ҳарфҳои «Ҳ, Ӯ, Қ, Ғ, Ӣ, Ҷ» вуҷуд надоранд. Ҳарфи «Х» мисли «хона» талаффуз мешавад."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Ushbu soʻzlarni tinglang va harflarning talaffuziga eʼtibor bering:",
              uz_cyr: "Ушбу сўзларни тингланг ва ҳарфларнинг талаффузига эътибор беринг:",
              tj: "Ин калимаҳоро гӯш кунед ва ба талаффузи ҳарфҳо диққат диҳед:"
            },
            russianText: "Ресторан, Сургут, Вход, Утро, Хорошо",
            tokens: [
              { text: "Ресторан,", case: "nom" },
              { text: "Сургут,", case: "nom" },
              { text: "Вход,", case: "nom" },
              { text: "Утро,", case: "nom" },
              { text: "Хорошо" }
            ],
            translation: {
              uz_lat: "Restoran, Surgut, Kirish (Vhod), Tong (Utro), Yaxshi (Xorosho)",
              uz_cyr: "Ресторан, Сургут, Кириш (Вход), Тонг (Утро), Яхши (Хорошо)",
              tj: "Тарабхона, Сургут, Даромадгоҳ (Вход), Субҳ (Утро), Хуб (Хорошо)"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "Ruscha «РЕСТОРАН» soʻzidagi «Р» va «С» harflari qanday oʻqiladi?",
              uz_cyr: "Русча «РЕСТОРАН» сўзидаги «Р» ва «С» ҳарфлари қандай ўқилади?",
              tj: "Ҳарфҳои «Р» ва «С» дар калимаи русии «РЕСТОРАН» чӣ гуна хонда мешаванд?"
            },
            options: [
              { id: 'a', text: "P va C (Pectopah)" },
              { id: 'b', text: "R va S (Restoran)" },
              { id: 'c', text: "R va K (Rektora)" }
            ],
            correctId: 'b',
            explanation: {
              uz_lat: "Toʻgʻri! Ruscha «Р» — bu [R] tovushi, «С» esa — [S] tovushidir.",
              uz_cyr: "Тўғри! Русча «Р» — бу [Р] товуши, «С» эса — [С] товушидир.",
              tj: "Дуруст! «Р»-и русӣ — овози [Р] ва «С» — овози [С] мебошад."
            }
          },
          {
            type: 'sentence_builder',
            question: {
              uz_lat: "«Xayrli tong, doʻstim!» gapini rus tilida tuzing:",
              uz_cyr: "«Хайрли тонг, дўстим!» гапини рус тилида тузинг:",
              tj: "Ҷумлаи «Субҳ ба хайр, дӯстам!»-ро ба забони русӣ созед:"
            },
            words: ["утро,", "Доброе", "друг!", "мой"],
            correctSentence: "Доброе утро, мой друг!",
            explanation: {
              uz_lat: "«Доброе утро» — Xayrli tong (oʻrta jinsda, chunki «утро» -о bilan tugaydi).",
              uz_cyr: "«Доброе утро» — Хайрли тонг (ўрта жинсда, чунки «утро» -о билан тугайди).",
              tj: "«Доброе утро» — Субҳ ба хайр (ҷинси миёна, зеро «утро» бо -о тамом мешавад)."
            }
          },
          {
            type: 'fill_blank',
            question: {
              uz_lat: "«Kirish» soʻzini rus tilida yozing (В _ о д):",
              uz_cyr: "«Кириш» сўзини рус тилида ёзинг (В _ о д):",
              tj: "Калимаи «Даромадгоҳ»-ро ба русӣ нависед (В _ о д):"
            },
            sentenceBefore: "На двери написано: ",
            sentenceAfter: " (Kirish / Даромадгоҳ).",
            correctAnswer: "Вход",
            explanation: {
              uz_lat: "«Вход» [fxot] deb talaffuz qilinadi, lekin «В» va «Х» harflari bilan yoziladi.",
              uz_cyr: "«Вход» [фхот] деб талаффуз қилинади, лекин «В» ва «Х» ҳарфлари билан ёзилади.",
              tj: "«Вход» [фхот] талаффуз мешавад, вале бо ҳарфҳои «В» ва «Х» навишта мешавад."
            }
          }
        ]
      },
      {
        id: 'a0-2',
        xp: 50,
        title: {
          uz_lat: "2-dars: Shovqinli undoshlar (Ж, Ш, Щ, Ч, Ц)",
          uz_cyr: "2-дарс: Шовқинли ундошлар (Ж, Ш, Щ, Ч, Ц)",
          tj: "Дарси 2: Ҳамсадоҳои шавшувдор (Ж, Ш, Щ, Ч, Ц)"
        },
        grammarBridge: {
          uz_lat: "Oʻzbek tilida «Ш» (sh) bor, lekin «Щ» yoʻq! «Щ» — bu yumshoq va choʻziq [shsh'] tovushi (masalan: борщ, спасибо/пожалуйста emas, щека). «Ц» esa [ts] kabi oʻqiladi (центр — tsentr).",
          uz_cyr: "Ўзбек тилида «Ш» бор, лекин «Щ» йўқ! «Щ» — юмшоқ ва чўзиқ [шш'] товуши. «Ц» эса [тс] каби ўқилади (центр — тсентр).",
          tj: "Дар забони тоҷикӣ «Ш» ва «Ч» ҳастанд, аммо «Щ» (талаффузи нарм ва дарози [шш']) ва «Ц» ([тс], мисли «центр») вуҷуд надоранд."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "«Ш» (qattiq) va «Щ» (yumshoq) farqini eshiting:",
              uz_cyr: "«Ш» (қаттиқ) ва «Щ» (юмшоқ) фарқини эшитинг:",
              tj: "Фарқи байни «Ш» (сахт) ва «Щ» (нарм)-ро гӯш кунед:"
            },
            russianText: "Машина, Борщ, Центр, Чай, Женщина",
            tokens: [
              { text: "Машина,", case: "nom" },
              { text: "Борщ,", case: "nom" },
              { text: "Центр,", case: "nom" },
              { text: "Чай,", case: "nom" },
              { text: "Женщина", case: "nom" }
            ],
            translation: {
              uz_lat: "Mashina, Borsh (shoʻrva), Markaz (Tsentr), Choy, Ayol (Jenshina)",
              uz_cyr: "Машина, Борш, Марказ (Центр), Чой, Аёл (Женщина)",
              tj: "Мошин, Борш, Марказ (Центр), Чой, Зан (Женщина)"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "«ЖИ» va «ШИ» birikmalari qanday talaffuz qilinadi?",
              uz_cyr: "«ЖИ» ва «ШИ» бирикмалари қандай талаффуз қилинади?",
              tj: "Таркибҳои «ЖИ» ва «ШИ» чӣ гуна талаффуз мешаванд?"
            },
            options: [
              { id: 'a', text: "Yumshoq: [ji], [shi]" },
              { id: 'b', text: "Qattiq: [jy], [shy] (ЖИ-ШИ пиши с буквой И!)" },
              { id: 'c', text: "Oʻqilmaydi" }
            ],
            correctId: 'b',
            explanation: {
              uz_lat: "Oltin qoida: ЖИ va ШИ har doim «И» bilan yoziladi, lekin qattiq «Ы» kabi [жы], [шы] oʻqiladi (машина -> машына).",
              uz_cyr: "Олтин қоида: ЖИ ва ШИ ҳар доим «И» билан ёзилади, лекин қаттиқ «Ы» каби [жы], [шы] ўқилади.",
              tj: "Қоидаи тиллоӣ: ЖИ ва ШИ ҳамеша бо «И» навишта мешаванд, вале сахт мисли [жы], [шы] хонда мешаванд."
            }
          },
          {
            type: 'sentence_builder',
            question: {
              uz_lat: "«Men shahar markazida yashayman» gapini tuzing:",
              uz_cyr: "«Мен шаҳар марказида яшайман» гапини тузинг:",
              tj: "Ҷумлаи «Ман дар маркази шаҳр зиндагӣ мекунам»-ро созед:"
            },
            words: ["центре", "живу", "Я", "города.", "в"],
            correctSentence: "Я живу в центре города.",
            explanation: {
              uz_lat: "«в центре» — Prepositional (Oʻrin-payt kelishigi), «города» — Genitive (Qaratqich kelishigi).",
              uz_cyr: "«в центре» — Ўрин-пайт келишиги, «города» — Қаратқич келишиги.",
              tj: "«в центре» — падежи пешояндӣ, «города» — падежи соҳибӣ."
            }
          }
        ]
      },
      {
        id: 'a0-3',
        xp: 50,
        title: {
          uz_lat: "3-dars: Yumshatish (Ь) va Ayirish (Ъ) belgilari",
          uz_cyr: "3-дарс: Юмшатиш (Ь) ва Айириш (Ъ) белгилари",
          tj: "Дарси 3: Аломати нармӣ (Ь) ва ҷудоӣ (Ъ)"
        },
        grammarBridge: {
          uz_lat: "«Ь» (мягкий знак) tovush bermaydi, lekin oʻzidan oldingi undoshni yumshatadi va soʻz maʼnosini oʻzgartiradi! Masalan: «брат» (aka/uka) vs «брать» (olmoq); «угол» (burchak) vs «уголь» (koʻmir).",
          uz_cyr: "«Ь» товуш бермайди, лекин ўзидан олдинги ундошни юмшатади ва маънони ўзгартиради: «брат» (ака) vs «брать» (олмоқ).",
          tj: "«Ь» овоз надорад, вале ҳамсадои пеш аз худро нарм мекунад ва маъноро дигар мекунад: «брат» (бародар) vs «брать» (гирифтан)."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Juftliklarni tinglang — Ь belgisi soʻz maʼnosini qanday oʻzgartiradi:",
              uz_cyr: "Жуфтликларни тингланг — Ь белгиси сўз маъносини қандай ўзгартиради:",
              tj: "Ҷуфтҳоро гӯш кунед — аломати Ь маънои калимаро чӣ гуна дигар мекунад:"
            },
            russianText: "Брат — Брать, Угол — Уголь, Подъезд, Семья",
            tokens: [
              { text: "Брат", case: "nom" },
              { text: "— Брать," },
              { text: "Угол", case: "nom" },
              { text: "— Уголь,", case: "nom" },
              { text: "Подъезд,", case: "nom" },
              { text: "Семья", case: "nom" }
            ],
            translation: {
              uz_lat: "Aka — Olmoq, Burchak — Koʻmir, Podyezd (kirish yoʻlagi), Oila",
              uz_cyr: "Ака — Олмоқ, Бурчак — Кўмир, Подъезд, Оила",
              tj: "Бародар — Гирифтан, Кунҷ — Ангишт, Даромадгоҳ (Подъезд), Оила"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "«БРАТЬ» soʻzining maʼnosi nima?",
              uz_cyr: "«БРАТЬ» сўзининг маъноси нима?",
              tj: "Маънои калимаи «БРАТЬ» чист?"
            },
            options: [
              { id: 'a', text: "Aka / Uka (Бародар)" },
              { id: 'b', text: "Olmoq (Гирифтан)" },
              { id: 'c', text: "Doʻst (Дӯст)" }
            ],
            correctId: 'b',
            explanation: {
              uz_lat: "Oxirida «Ь» boʻlsa — bu feʼl (брать = olmoq). «Ь» boʻlmasa — «брат» (aka/uka).",
              uz_cyr: "Охирида «Ь» бўлса — бу феъл (брать = олмоқ). «Ь» бўлмаса — «брат» (ака/ука).",
              tj: "Агар дар охир «Ь» бошад — ин феъл аст (брать = гирифтан). Бе «Ь» — «брат» (бародар)."
            }
          },
          {
            type: 'fill_blank',
            question: {
              uz_lat: "«Oila» soʻzini toʻgʻri yozing (Сем_я):",
              uz_cyr: "«Оила» сўзини тўғри ёзинг (Сем_я):",
              tj: "Калимаи «Оила»-ро дуруст нависед (Сем_я):"
            },
            sentenceBefore: "Моя большая ",
            sentenceAfter: " живёт в Ташкенте / Душанбе.",
            correctAnswer: "семья",
            explanation: {
              uz_lat: "«Семья» soʻzida ajratuvchi yumshatish belgisi «ь» yoziladi.",
              uz_cyr: "«Семья» сўзида ажратувчи юмшатиш белгиси «ь» ёзилади.",
              tj: "Дар калимаи «семья» аломати ҷудокунандаи «ь» навишта мешавад."
            }
          }
        ]
      },
      {
        id: 'a0-4',
        xp: 50,
        title: {
          uz_lat: "4-dars: Urgʻu va «Akanye» (О → А qoidasi)",
          uz_cyr: "4-дарс: Урғу ва «Аканье» (О → А қоидаси)",
          tj: "Дарси 4: Зада (Ударение) ва «Аканье» (О → А)"
        },
        grammarBridge: {
          uz_lat: "Rus tilida urgʻu erkin va harakatchan! Eng muhim qoida («Аканье»): urgʻusiz «О» harfi har doim «А» kabi oʻqiladi! Masalan: «МОЛОКО» yoziladi, lekin [малако́] deb oʻqiladi!",
          uz_cyr: "Энг муҳим қоида («Аканье»): урғусиз «О» ҳарфи ҳар доим «А» каби ўқилади! Масалан: «МОЛОКО» ёзилади, лекин [малако́] деб ўқилади!",
          tj: "Қоидаи муҳимтарин («Аканье»): ҳарфи «О»-и безада ҳамеша мисли «А» хонда мешавад! Масалан: «МОЛОКО» навишта мешавад, вале [малако́] хонда мешавад!"
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "«О» harfi urgʻusiz holatda qanday «А» ga aylanishini tinglang:",
              uz_cyr: "«О» ҳарфи урғусиз ҳолатда қандай «А» га айланишини тингланг:",
              tj: "Гӯш кунед, ки чӣ тавр ҳарфи «О» бе зада ба «А» табдил меёбад:"
            },
            russianText: "Молоко, Спасибо, Москва, Работа, Документы",
            tokens: [
              { text: "Молоко,", case: "nom" },
              { text: "Спасибо," },
              { text: "Москва,", case: "nom" },
              { text: "Работа,", case: "nom" },
              { text: "Документы", case: "nom" }
            ],
            translation: {
              uz_lat: "Sut [malako], Rahmat [spasiba], Moskva [Maskva], Ish [rabota], Hujjatlar [dakumenty]",
              uz_cyr: "Сут [малако], Раҳмат [спасиба], Москва [Масква], Иш [работа], Ҳужжатлар",
              tj: "Шир [малако], Ташаккур [спасиба], Маскав [Масква], Кор [работа], Ҳуҷҷатҳо"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "«СПАСИБО» soʻzi jonli rus nutqida qanday talaffuz qilinadi?",
              uz_cyr: "«СПАСИБО» сўзи жонли рус нутқида қандай талаффуз қилинади?",
              tj: "Калимаи «СПАСИБО» дар нутқи зиндаи русӣ чӣ гуна талаффуз мешавад?"
            },
            options: [
              { id: 'a', text: "[спаси́бо] — oxirida aniq O bilan" },
              { id: 'b', text: "[спаси́ба] — oxiridagi urgʻusiz O «А» kabi" },
              { id: 'c', text: "[спаси́бу]" }
            ],
            correctId: 'b',
            explanation: {
              uz_lat: "Toʻgʻri! Urgʻu «И» ga tushgani uchun oxiridagi «О» qisqarib [а] kabi talaffuz etiladi.",
              uz_cyr: "Тўғри! Урғу «И» га тушгани учун охиридаги «О» қисқариб [а] каби талаффуз этилади.",
              tj: "Дуруст! Азбаски зада ба «И» меафтад, «О»-и охир кӯтоҳ шуда мисли [а] талаффуз мешавад."
            }
          },
          {
            type: 'sentence_builder',
            question: {
              uz_lat: "«Katta rahmat, hammasi yaxshi!» gapini tuzing:",
              uz_cyr: "«Катта раҳмат, ҳаммаси яхши!» гапини тузинг:",
              tj: "Ҷумлаи «Ташаккури зиёд, ҳамааш хуб аст!»-ро созед:"
            },
            words: ["хорошо!", "спасибо,", "Большое", "всё"],
            correctSentence: "Большое спасибо, всё хорошо!",
            explanation: {
              uz_lat: "«Большое» [бальшо́йэ] va «хорошо» [харашо́] soʻzlarida urgʻusiz O harflari A boʻlib oʻqiladi.",
              uz_cyr: "«Большое» [бальшо́йэ] ва «хорошо» [харашо́] сўзларида урғусиз О ҳарфлари А бўлиб ўқилади.",
              tj: "Дар калимаҳои «Большое» [бальшо́йэ] ва «хорошо» [харашо́] ҳарфҳои О-и безада мисли А хонда мешаванд."
            }
          }
        ]
      }
    ]
  },
  {
    id: 'A1',
    level: 'A1',
    unlocked: true,
    color: 'from-emerald-600 to-teal-600',
    title: {
      uz_lat: "A1: Hayotiy muloqot va Jins (Род)",
      uz_cyr: "A1: Ҳаётий мулоқот ва Жинс (Род)",
      tj: "A1: Муоширати рӯзмарра ва Ҷинс (Род)"
    },
    desc: {
      uz_lat: "Oʻzbek va tojik tillarida yoʻq boʻlgan grammatik jins (Он / Она / Оно) va ilk kelishiklar.",
      uz_cyr: "Ўзбек ва тожик тилларида йўқ бўлган грамматик жинс (Он / Она / Оно) ва илк келишиклар.",
      tj: "Ҷинси грамматикӣ (Он / Она / Оно), ки дар забонҳои тоҷикӣ ва ӯзбекӣ нест, ва падежҳои аввал."
    },
    lessons: [
      {
        id: 'a1-1',
        xp: 60,
        title: {
          uz_lat: "1-dars: Rus tilida Jins (Мужской, Женский, Средний род)",
          uz_cyr: "1-дарс: Рус тилида Жинс (Мужской, Женский, Средний род)",
          tj: "Дарси 1: Ҷинс дар забони русӣ (Мужской, Женский, Средний)"
        },
        grammarBridge: {
          uz_lat: "Oʻzbek va tojik tillarida hamma narsa «U» (Ў / Ӯ) deyiladi. Rus tilida esa HAR BIR predmetning jinsi bor! Undosh bilan tugasa — Он (erkak jinsi: стол, паспорт), -А/-Я bilan tugasa — Она (ayol jinsi: книга, виза), -О/-Е bilan tugasa — Оно (oʻrta jins: окно, море).",
          uz_cyr: "Ўзбек ва тожик тилларида ҳамма нарса «У» дейилади. Рус тилида эса ҲАР БИР предметнинг жинси бор! Ундош билан тугаса — Он (паспорт), -А/-Я билан тугаса — Она (книга), -О/-Е билан тугаса — Оно (окно).",
          tj: "Дар забонҳои тоҷикӣ ва ӯзбекӣ барои ҳама «Ӯ / Вай» мегӯем. Дар русӣ бошад, ҲАР ЯК ашё ҷинс дорад! Бо ҳамсадо тамом шавад — Он (паспорт), бо -А/-Я — Она (книга), бо -О/-Е — Оно (окно)."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "«Мой» (mening - erkak jinsi) va «Моя» (mening - ayol jinsi) farqini eshiting:",
              uz_cyr: "«Мой» (менинг - эркак жинси) ва «Моя» (менинг - аёл жинси) фарқини эшитинг:",
              tj: "Фарқи «Мой» (ҷинси мардона) ва «Моя» (ҷинси занона)-ро гӯш кунед:"
            },
            russianText: "Мой паспорт, Моя регистрация, Моё место, Я живу в Москве",
            tokens: [
              { text: "Мой паспорт,", case: "nom" },
              { text: "Моя регистрация,", case: "nom" },
              { text: "Моё место,", case: "nom" },
              { text: "Я живу" },
              { text: "в Москве", case: "pre" }
            ],
            translation: {
              uz_lat: "Mening pasportim (Он), Mening registratsiyam (Она), Mening joyim (Оно), Men Moskvada yashayman",
              uz_cyr: "Менинг паспортим (Он), Менинг регистрациям (Она), Менинг жойим (Оно), Мен Москвада яшайман",
              tj: "Шиносномаи ман (Он), Қайди ман (Она), Ҷои ман (Оно), Ман дар Маскав зиндагӣ мекунам"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "«Работа» (ish) soʻzi qaysi jinsga kiradi va «Mening ishim» qanday boʻladi?",
              uz_cyr: "«Работа» (иш) сўзи қайси жинсга киради ва «Менинг ишим» қандай бўлади?",
              tj: "Калимаи «Работа» (кор) ба кадом ҷинс дохил мешавад ва «Кори ман» чӣ гуна аст?"
            },
            options: [
              { id: 'a', text: "Мой работа (Мужской род)" },
              { id: 'b', text: "Моя работа (Женский род, chunki -А bilan tugaydi)" },
              { id: 'c', text: "Моё работа (Средний род)" }
            ],
            correctId: 'b',
            explanation: {
              uz_lat: "Barakalla! «Работа» soʻzi -А harfi bilan tugaydi, shuning uchun u Женский род (Она) va «Моя работа» deyiladi.",
              uz_cyr: "Баракалла! «Работа» сўзи -А ҳарфи билан тугайди, шунинг учун у Женский род (Она) ва «Моя работа» дейилади.",
              tj: "Офарин! Калимаи «работа» бо ҳарфи -А тамом мешавад, бинобар ин Женский род (Она) ва «Моя работа» мешавад."
            }
          },
          {
            type: 'sentence_builder',
            question: {
              uz_lat: "«Mening hujjatlarim sumkada» gapini tuzing:",
              uz_cyr: "«Менинг ҳужжатларим сумкада» гапини тузинг:",
              tj: "Ҷумлаи «Ҳуҷҷатҳои ман дар сумка ҳастанд»-ро созед:"
            },
            words: ["сумке.", "документы", "Мои", "в"],
            correctSentence: "Мои документы в сумке.",
            explanation: {
              uz_lat: "«Мои документы» — koʻplik (Nominative), «в сумке» — qayerda? (Prepositional kelishigi).",
              uz_cyr: "«Мои документы» — кўплик (Бош келишик), «в сумке» — қаерда? (Ўрин-пайт келишиги).",
              tj: "«Мои документы» — шакли ҷамъ, «в сумке» — дар куҷо? (падежи пешояндӣ)."
            }
          }
        ]
      },
      {
        id: 'a1-2',
        xp: 60,
        title: {
          uz_lat: "2-dars: Salomlashish, Tanishish va Sonlar (1–100)",
          uz_cyr: "2-дарс: Саломлашиш, Танишиш ва Сонлар (1–100)",
          tj: "Дарси 2: Салом, Шиносоӣ ва Шумораҳо (1–100)"
        },
        grammarBridge: {
          uz_lat: "Oʻzbek tilida «Mening ismim...» deyiladi. Rus tilida esa «Меня зовут...» (soʻzma-soʻz: «Meni chaqirishadi...», bu yerda «Меня» — Tushum kelishigi / Accusative).",
          uz_cyr: "Ўзбек тилида «Менинг исмим...» дейилади. Рус тилида эса «Меня зовут...» («Меня» — Тушум келишиги).",
          tj: "Дар тоҷикӣ «Номи ман...» мегӯем. Дар русӣ бошад «Меня зовут...» (шакли падежи мафъулии «я» — «меня») истифода мешавад."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Tanishish va yoshni aytish iboralarini tinglang:",
              uz_cyr: "Танишиш ва ёшни айтиш ибораларини тингланг:",
              tj: "Ибораҳои шиносоӣ ва гуфтани синну солро гӯш кунед:"
            },
            russianText: "Здравствуйте! Меня зовут Рустам, мне двадцать пять лет. Очень приятно!",
            tokens: [
              { text: "Здравствуйте!" },
              { text: "Меня", case: "acc" },
              { text: "зовут" },
              { text: "Рустам,", case: "nom" },
              { text: "мне", case: "dat" },
              { text: "двадцать пять лет.", case: "gen" },
              { text: "Очень приятно!" }
            ],
            translation: {
              uz_lat: "Assalomu alaykum! Mening ismim Rustam, yoshim yigirma beshda. Tanishganimdan xursandman!",
              uz_cyr: "Ассалому алайкум! Менинг исмим Рустам, ёшим йигирма бешда. Танишганимдан хурсандман!",
              tj: "Ассалому алайкум! Номи ман Рустам, ман бисту панҷсола ҳастам. Аз шиносоӣ шодам!"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "«Sizning ismingiz nima?» deb hurmat bilan qanday soʻraladi?",
              uz_cyr: "«Сизнинг исмингиз нима?» деб ҳурмат билан қандай сўралади?",
              tj: "«Номи Шумо чист?»-ро бо эҳтиром чӣ тавр мепурсанд?"
            },
            options: [
              { id: 'a', text: "Как вас зовут?" },
              { id: 'b', text: "Кто ты зовут?" },
              { id: 'c', text: "Как мы зовут?" }
            ],
            correctId: 'a',
            explanation: {
              uz_lat: "Toʻgʻri! «Как вас зовут?» — hurmat shakli (Siz). Doʻstlarga esa «Как тебя зовут?» deyiladi.",
              uz_cyr: "Тўғри! «Как вас зовут?» — ҳурмат шакли (Сиз). Дўстларга эса «Как тебя зовут?» дейилади.",
              tj: "Дуруст! «Как вас зовут?» — шакли эҳтиром (Шумо). Ба дӯстон «Как тебя зовут?» мегӯянд."
            }
          },
          {
            type: 'sentence_builder',
            question: {
              uz_lat: "«Men Oʻzbekistondan / Tojikistondan keldim» gapini tuzing:",
              uz_cyr: "«Мен Ўзбекистондан / Тожикистондан келдим» гапини тузинг:",
              tj: "Ҷумлаи «Ман аз Тоҷикистон / Ӯзбекистон омадам»-ро созед:"
            },
            words: ["из", "приехал", "Я", "Ташкента."],
            correctSentence: "Я приехал из Ташкента.",
            explanation: {
              uz_lat: "«из + Genitive (Ташкента / Душанбе)» — qayerdan kelganlikni bildiradi.",
              uz_cyr: "«из + Родительный падеж (Ташкента)» — қаердан келганликни билдиради.",
              tj: "«из + падежи соҳибӣ (Ташкента)» — аз куҷо омаданро нишон медиҳад."
            }
          }
        ]
      },
      {
        id: 'a1-3',
        xp: 60,
        title: {
          uz_lat: "3-dars: Doʻkonda, Bozor va Narx soʻrash",
          uz_cyr: "3-дарс: Дўконда, Бозор ва Нарх сўраш",
          tj: "Дарси 3: Дар мағоза, Бозор ва Пурсидани нарх"
        },
        grammarBridge: {
          uz_lat: "Rus tilida narx soʻrash uchun «Сколько стоит...?» (birlik: non, suv) va «Сколько стоят...?» (koʻplik: olma, pomidorlar) ishlatiladi.",
          uz_cyr: "Рус тилида нарх сўраш учун «Сколько стоит...?» (бирлик) ва «Сколько стоят...?» (кўплик) ишлатилади.",
          tj: "Дар русӣ барои пурсидани нарх «Сколько стоит...?» (танҳо) ва «Сколько стоят...?» (ҷамъ) истифода мешавад."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Doʻkondagi xarid iboralarini tinglang:",
              uz_cyr: "Дўкондаги харид ибораларини тингланг:",
              tj: "Ибораҳои харидро дар мағоза гӯш кунед:"
            },
            russianText: "Сколько стоит килограмм яблок? Дайте, пожалуйста, пакет и чек",
            tokens: [
              { text: "Сколько стоит" },
              { text: "килограмм", case: "nom" },
              { text: "яблок?", case: "gen" },
              { text: "Дайте, пожалуйста," },
              { text: "пакет", case: "acc" },
              { text: "и" },
              { text: "чек", case: "acc" }
            ],
            translation: {
              uz_lat: "Bir kilogramm olma necha pul turadi? Iltimos, paket va chek bering",
              uz_cyr: "Бир килограмм олма неча пул туради? Илтимос, пакет ва чек беринг",
              tj: "Як килограмм себ чанд пул меистад? Лутфан, халта ва чек диҳед"
            }
          },
          {
            type: 'fill_blank',
            question: {
              uz_lat: "«Karta orqali toʻlash mumkinmi?» gapini toʻldiring (картой / к _ р т о й):",
              uz_cyr: "«Карта орқали тўлаш мумкинми?» гапини тўлдиринг:",
              tj: "Ҷумлаи «Бо корт пардохт кардан мумкин аст?»-ро пур кунед:"
            },
            sentenceBefore: "Можно оплатить банковской ",
            sentenceAfter: "?",
            correctAnswer: "картой",
            explanation: {
              uz_lat: "«Картой» — Творительный падеж (nima bilan? — karta bilan).",
              uz_cyr: "«Картой» — Творительный падеж (нима билан? — карта билан).",
              tj: "«Картой» — падежи восита (бо чӣ? — бо корт)."
            }
          }
        ]
      },
      {
        id: 'a1-4',
        xp: 60,
        title: {
          uz_lat: "4-dars: Oila va Hozirgi zamon feʼllari",
          uz_cyr: "4-дарс: Оила ва Ҳозирги замон феъллари",
          tj: "Дарси 4: Оила ва Феълҳои замони ҳозира"
        },
        grammarBridge: {
          uz_lat: "Oʻzbek tilida «Menda aka bor» deyiladi. Rus tilida esa «У меня есть брат» (soʻzma-soʻz: «Mening yonimda aka bor») tuzilmasi ishlatiladi!",
          uz_cyr: "Ўзбек тилида «Менда ака бор» дейилади. Рус тилида эса «У меня есть брат» тузилмаси ишлатилади!",
          tj: "Дар тоҷикӣ «Ман бародар дорам» мегӯем. Дар русӣ бошад «У меня есть брат» (падежи соҳибии «меня») истифода мешавад!"
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "«У меня есть...» konstruksiyasini tinglang:",
              uz_cyr: "«У меня есть...» конструкциясини тингланг:",
              tj: "Сохтори «У меня есть...»-ро гӯш кунед:"
            },
            russianText: "У меня есть старший брат и младшая сестра. Они живут дома",
            tokens: [
              { text: "У" },
              { text: "меня", case: "gen" },
              { text: "есть" },
              { text: "старший брат", case: "nom" },
              { text: "и" },
              { text: "младшая сестра.", case: "nom" },
              { text: "Они живут дома" }
            ],
            translation: {
              uz_lat: "Mening akam va singlim bor. Ular uyda yashashadi",
              uz_cyr: "Менинг акам ва синглим бор. Улар уйда яшашади",
              tj: "Ман бародари калонӣ ва хоҳари хурдӣ дорам. Онҳо дар хона зиндагӣ мекунанд"
            }
          },
          {
            type: 'sentence_builder',
            question: {
              uz_lat: "«Mening vaqtim bor» gapini tuzing:",
              uz_cyr: "«Менинг вақтим бор» гапини тузинг:",
              tj: "Ҷумлаи «Ман вақт дорам»-ро созед:"
            },
            words: ["есть", "меня", "время.", "У"],
            correctSentence: "У меня есть время.",
            explanation: {
              uz_lat: "«У меня есть время» — «время» oʻrta jinsdagi istisno ot.",
              uz_cyr: "«У меня есть время» — «время» ўрта жинсдаги истисно от.",
              tj: "«У меня есть время» — «время» исми истисноии ҷинси миёна аст."
            }
          }
        ]
      }
    ]
  },
  {
    id: 'A2',
    level: 'A2',
    unlocked: true,
    color: 'from-amber-500 to-orange-600',
    title: {
      uz_lat: "A2: Ish, Hujjatlar va Harakat feʼllari",
      uz_cyr: "A2: Иш, Ҳужжатлар ва Ҳаракат феъллари",
      tj: "A2: Кор, Ҳуҷҷатҳо ва Феълҳои ҳаракат"
    },
    desc: {
      uz_lat: "Patent/RVP, shifokor qabulida, идти/ходить feʼllari va asosiy kelishiklar.",
      uz_cyr: "Патент/РВП, шифокор қабулида, идти/ходить феъллари ва асосий келишиклар.",
      tj: "Патент/РВП, назди духтур, феълҳои идти/ходить ва падежҳои асосӣ."
    },
    lessons: [
      {
        id: 'a2-1',
        xp: 70,
        title: {
          uz_lat: "1-dars: Hujjatlar, Migratsiya markazi va Bank",
          uz_cyr: "1-дарс: Ҳужжатлар, Миграция маркази ва Банк",
          tj: "Дарси 1: Ҳуҷҷатҳо, Маркази муҳоҷират ва Бонк"
        },
        grammarBridge: {
          uz_lat: "Oʻzbek tilida «-ga» qoʻshimchasi (ishga, bankka) ishlatiladi. Rus tilida yoʻnalishni (Куда? — Qayerga?) bildirish uchun «В / НА + Accusative (Tushum kelishigi)» qoʻllanadi: на работу, в банк, в поликлинику.",
          uz_cyr: "Ўзбек тилида «-га» қўшимчаси (ишга, банкка) ишлатилади. Рус тилида йўналишни (Куда? — Қаерга?) билдириш учун «В / НА + Винительный падеж» қўлланади: на работу, в банк.",
          tj: "Дар забони тоҷикӣ пешоянди «ба» (ба кор, ба бонк) истифода мешавад. Дар русӣ барои самт (Куда? — Ба куҷо?) «В / НА + Винительный падеж» меояд: на работу, в банк."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Rasmiy joylarda kerak boʻladigan iboralarni tinglang:",
              uz_cyr: "Расмий жойларда керак бўладиган ибораларни тингланг:",
              tj: "Ибораҳоеро, ки дар ҷойҳои расмӣ лозиманд, гӯш кунед:"
            },
            russianText: "Мне нужно оформить патент и открыть банковскую карту",
            tokens: [
              { text: "Мне", case: "dat" },
              { text: "нужно оформить" },
              { text: "патент", case: "acc" },
              { text: "и открыть" },
              { text: "банковскую карту", case: "acc" }
            ],
            translation: {
              uz_lat: "Menga patent rasmiylashtirish va bank kartasini ochish kerak",
              uz_cyr: "Менга патент расмийлаштириш ва банк картасини очиш керак",
              tj: "Ба ман барасмиятдарории патент ва кушодани корти бонкӣ лозим аст"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "«Men ertaga migratsiya markaziga boraman» gapini toʻgʻri toping:",
              uz_cyr: "«Мен эртага миграция марказига бораман» гапини тўғри топинг:",
              tj: "Ҷумлаи «Ман пагоҳ ба маркази муҳоҷират меравам»-ро дуруст интихоб кунед:"
            },
            options: [
              { id: 'a', text: "Я завтра пойду в миграционный центр (Accusative)" },
              { id: 'b', text: "Я завтра пойду в миграционном центре (Prepositional)" },
              { id: 'c', text: "Я завтра пойду миграционный центр" }
            ],
            correctId: 'a',
            explanation: {
              uz_lat: "«Куда?» (Qayerga?) savoliga «в миграционный центр» (Tushum kelishigi) javob beradi.",
              uz_cyr: "«Куда?» (Қаерга?) саволига «в миграционный центр» (Тушум келишиги) жавоб беради.",
              tj: "Ба саволи «Куда?» (Ба куҷо?) «в миграционный центр» (падежи мафъулӣ) ҷавоб медиҳад."
            }
          },
          {
            type: 'sentence_builder',
            question: {
              uz_lat: "«Iltimos, kvitansiyani bering» gapini tuzing:",
              uz_cyr: "«Илтимос, квитанцияни беринг» гапини тузинг:",
              tj: "Ҷумлаи «Лутфан, расидро (квитансияро) диҳед»-ро созед:"
            },
            words: ["квитанцию.", "Дайте,", "пожалуйста,"],
            correctSentence: "Дайте, пожалуйста, квитанцию.",
            explanation: {
              uz_lat: "«Квитанция» (-я) Tushum kelishigida «квитанцию» shakliga oʻzgaradi.",
              uz_cyr: "«Квитанция» (-я) Тушум келишигида «квитанцию» шаклига ўзгаради.",
              tj: "«Квитанция» (-я) дар падежи мафъулӣ ба «квитанцию» табдил меёбад."
            }
          }
        ]
      },
      {
        id: 'a2-2',
        xp: 70,
        title: {
          uz_lat: "2-dars: Harakat feʼllari (Идти / Ходить, Ехать / Ездить)",
          uz_cyr: "2-дарс: Ҳаракат феъллари (Идти / Ходить, Ехать / Ездить)",
          tj: "Дарси 2: Феълҳои ҳаракат (Идти / Ходить, Ехать / Ездить)"
        },
        grammarBridge: {
          uz_lat: "Oʻzbek va tojik tillarida bitta «bormoq / рафтан» feʼli bor. Rus tilida esa piyoda yurish (идти/ходить) va transportda borish (ехать/ездить) alohida feʼllar bilan aytiladi!",
          uz_cyr: "Ўзбек ва тожик тилларида битта «бормоқ / рафтан» феъли бор. Рус тилида эса пиёда юриш (идти/ходить) ва транспортда бориш (ехать/ездить) алоҳида феъллар билан айтилади!",
          tj: "Дар забонҳои тоҷикӣ ва ӯзбекӣ як феъли «рафтан / бормоқ» ҳаст. Дар русӣ бошад, пиёда рафтан (идти/ходить) ва бо нақлиёт рафтан (ехать/ездить) бо феълҳои гуногун ифода мешаванд!"
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Hozir yoʻlda boʻlsangiz «иду / еду», har kuni borsangiz «хожу / езжу» ishlatiladi:",
              uz_cyr: "Ҳозир йўлда бўлсангиз «иду / еду», ҳар куни борсангиз «хожу / езжу» ишлатилади:",
              tj: "Агар ҳоло дар роҳ бошед «иду / еду», агар ҳар рӯз равед «хожу / езжу» истифода мешавад:"
            },
            russianText: "Сейчас я еду на метро, но обычно я хожу пешком",
            tokens: [
              { text: "Сейчас я еду" },
              { text: "на метро,", case: "pre" },
              { text: "но обычно я хожу пешком" }
            ],
            translation: {
              uz_lat: "Hozir men metroda ketyapman, lekin odatda piyoda yuraman",
              uz_cyr: "Ҳозир мен метрода кетяпман, лекин одатда пиёда юраман",
              tj: "Ҳоло ман бо метро рафта истодаам, вале одатан пиёда мегардам"
            }
          },
          {
            type: 'fill_blank',
            question: {
              uz_lat: "Boʻsh joyni toʻldiring (Men har kuni metroda boraman — ез_у):",
              uz_cyr: "Бўш жойни тўлдиринг (Мен ҳар куни метрода бораман — ез_у):",
              tj: "Ҷои холиро пур кунед (Ман ҳар рӯз бо метро меравам — ез_у):"
            },
            sentenceBefore: "Каждый день я ",
            sentenceAfter: " на работу на автобусе.",
            correctAnswer: "езжу",
            explanation: {
              uz_lat: "Muntazam transportda borish uchun «ездить» feʼlining 1-shaxs shakli «я езжу» ishlatiladi.",
              uz_cyr: "Мунтазам транспортда бориш учун «ездить» феълининг 1-шахс шакли «я езжу» ишлатилади.",
              tj: "Барои рафтуомади доимӣ бо нақлиёт шакли шахси 1-уми «ездить» — «я езжу» меояд."
            }
          }
        ]
      },
      {
        id: 'a2-3',
        xp: 70,
        title: {
          uz_lat: "3-dars: Shifokor qabulida va Dorixonada",
          uz_cyr: "3-дарс: Шифокор қабулида ва Дорихонада",
          tj: "Дарси 3: Дар қабули духтур ва Дорухона"
        },
        grammarBridge: {
          uz_lat: "Ogʻriqni aytish uchun «У меня болит...» (birlik: bosh, tomoq) va «У меня болят...» (koʻplik: tishlar, oyoqlar) ishlatiladi.",
          uz_cyr: "Оғриқни айтиш учун «У меня болит...» (бирлик) ва «У меня болят...» (кўплик) ишлатилади.",
          tj: "Барои гуфтани дард «У меня болит...» (танҳо: сар, гулӯ) ва «У меня болят...» (ҷамъ: дандонҳо, пойҳо) истифода мешавад."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Shifokor va dorixonada kerakli iboralarni tinglang:",
              uz_cyr: "Шифокор ва дорихонада керакли ибораларни тингланг:",
              tj: "Ибораҳои заруриро назди духтур ва дар дорухона гӯш кунед:"
            },
            russianText: "У меня высокая температура и болит горло. Дайте лекарство от простуды",
            tokens: [
              { text: "У" },
              { text: "меня", case: "gen" },
              { text: "высокая температура", case: "nom" },
              { text: "и болит" },
              { text: "горло.", case: "nom" },
              { text: "Дайте" },
              { text: "лекарство", case: "acc" },
              { text: "от простуды", case: "gen" }
            ],
            translation: {
              uz_lat: "Mening haroratim baland va tomogʻim ogʻriyapti. Shamollashga qarshi dori bering",
              uz_cyr: "Менинг ҳароратим баланд ва томоғим оғрияпти. Шамоллашга қарши дори беринг",
              tj: "Ман таби баланд дорам ва гулӯям дард мекунад. Доруи зидди шамолхӯрӣ диҳед"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "«Mening boshim ogʻriyapti» gapini toʻgʻri toping:",
              uz_cyr: "«Менинг бошим оғрияпти» гапини тўғри топинг:",
              tj: "Ҷумлаи «Сари ман дард мекунад»-ро дуруст интихоб кунед:"
            },
            options: [
              { id: 'a', text: "У меня болит голова" },
              { id: 'b', text: "Я болит голова" },
              { id: 'c', text: "У меня болят голова" }
            ],
            correctId: 'a',
            explanation: {
              uz_lat: "«Голова» birlikda boʻlgani uchun «болит» ishlatiladi.",
              uz_cyr: "«Голова» бирликда бўлгани учун «болит» ишлатилади.",
              tj: "Азбаски «голова» танҳо аст, «болит» истифода мешавад."
            }
          }
        ]
      },
      {
        id: 'a2-4',
        xp: 70,
        title: {
          uz_lat: "4-dars: Kvartira ijarasi va Uy-joy shartlari",
          uz_cyr: "4-дарс: Квартира ижараси ва Уй-жой шартлари",
          tj: "Дарси 4: Иҷораи хона ва Шароити манзил"
        },
        grammarBridge: {
          uz_lat: "Ijaraga olish — «снять квартиру», ijaraga berish — «сдать квартиру». Oylik toʻlov: «оплата в месяц» + «коммунальные услуги» (kommunal xizmatlar).",
          uz_cyr: "Ижарага олиш — «снять квартиру», ижарага бериш — «сдать квартиру».",
          tj: "Ба иҷора гирифтан — «снять квартиру», ба иҷора додан — «сдать квартиру»."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Uy egasi bilan suhbat iboralarini tinglang:",
              uz_cyr: "Уй эгаси билан суҳбат ибораларини тингланг:",
              tj: "Ибораҳои суҳбатро бо соҳибхона гӯш кунед:"
            },
            russianText: "Мы хотим снять двухкомнатную квартиру на длительный срок без посредников",
            tokens: [
              { text: "Мы хотим снять" },
              { text: "двухкомнатную квартиру", case: "acc" },
              { text: "на длительный срок", case: "acc" },
              { text: "без посредников", case: "gen" }
            ],
            translation: {
              uz_lat: "Biz vositachilarsiz uzoq muddatga ikki xonali kvartirani ijaraga olmoqchimiz",
              uz_cyr: "Биз воситачиларсиз узоқ муддатга икки хонали квартира ижарага олмоқчимиз",
              tj: "Мо мехоҳем хонаи дуҳуҷрагиро ба муддати дароз бе миёнарав иҷора гирем"
            }
          },
          {
            type: 'sentence_builder',
            question: {
              uz_lat: "«Kommunal xizmatlar narxga kiritilganmi?» gapini tuzing:",
              uz_cyr: "«Коммунал хизматлар нархга киритилганми?» гапини тузинг:",
              tj: "Ҷумлаи «Хизматрасониҳои коммуналӣ ба нарх дохиланд?»-ро созед:"
            },
            words: ["в", "включены", "Коммунальные", "стоимость?", "услуги"],
            correctSentence: "Коммунальные услуги включены в стоимость?",
            explanation: {
              uz_lat: "«в стоимость» — Tushum kelishigi (Accusative).",
              uz_cyr: "«в стоимость» — Тушум келишиги.",
              tj: "«в стоимость» — падежи мафъулӣ."
            }
          }
        ]
      }
    ]
  },
  {
    id: 'B1',
    level: 'B1',
    unlocked: true,
    color: 'from-purple-600 to-indigo-600',
    title: {
      uz_lat: "B1: Barcha 6 ta kelishik va Feʼl turlari (СВ/НСВ)",
      uz_cyr: "B1: Барча 6 та келишик ва Феъл турлари (СВ/НСВ)",
      tj: "B1: Ҳамаи 6 падеж ва Намудҳои феъл (СВ/НСВ)"
    },
    desc: {
      uz_lat: "Tugallangan va tugallanmagan feʼllar (делать / сделать), erkin suhbat.",
      uz_cyr: "Тугалланган ва тугалланмаган феъллар (делать / сделать), эркин суҳбат.",
      tj: "Феълҳои мукаммал ва номукаммал (делать / сделать), суҳбати озод."
    },
    lessons: [
      {
        id: 'b1-1',
        xp: 80,
        title: {
          uz_lat: "1-dars: Feʼl turlari (НСВ: делать vs СВ: сделать)",
          uz_cyr: "1-дарс: Феъл турлари (НСВ: делать vs СВ: сделать)",
          tj: "Дарси 1: Намудҳои феъл (НСВ: делать vs СВ: сделать)"
        },
        grammarBridge: {
          uz_lat: "Rus tilida deyarli har bir feʼlning jufti bor: НСВ (jarayon / takrorlanish: «я делал» = qilayotgan edim) va СВ (aniq natija: «я сделал» = qilib boʻldim).",
          uz_cyr: "Рус тилида деярли ҳар бир феълнинг жуфти бор: НСВ (жараён: «я делал» = қилаётган эдим) ва СВ (аниқ натижа: «я сделал» = қилиб бўлдим).",
          tj: "Дар забони русӣ қариб ҳар як феъл ҷуфт дорад: НСВ (раванд: «я делал» = мекардам) ва СВ (натиҷаи анҷомёфта: «я сделал» = кардам / ба охир расондам)."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Jarayon (НСВ) va natija (СВ) oʻrtasidagi farqni tinglang:",
              uz_cyr: "Жараён (НСВ) ва натижа (СВ) ўртасидаги фарқни тингланг:",
              tj: "Фарқи байни раванд (НСВ) ва натиҷа (СВ)-ро гӯш кунед:"
            },
            russianText: "Я долго решал эту задачу и наконец решил её!",
            tokens: [
              { text: "Я долго решал" },
              { text: "эту задачу", case: "acc" },
              { text: "и наконец решил её!" }
            ],
            translation: {
              uz_lat: "Men bu masalani uzoq yechdim (jarayon) va nihoyat yechib boʻldim (natija)!",
              uz_cyr: "Мен бу масалани узоқ ечдим (жараён) ва ниҳоят ечиб бўлдим (натижа)!",
              tj: "Ман ин масъаларо дер ҳал мекардам (раванд) ва ниҳоят онро ҳал кардам (натиҷа)!"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "«Men shartnomani imzolab boʻldim (natija!)» deyish uchun qaysi feʼl kerak?",
              uz_cyr: "«Мен шартномани имзолаб бўлдим (натижа!)» дейиш учун қайси феъл керак?",
              tj: "Барои гуфтани «Ман шартномаро имзо кардам (натиҷа!)» кадом феъл лозим аст?"
            },
            options: [
              { id: 'a', text: "Я подписывал договор (НСВ — jarayon)" },
              { id: 'b', text: "Я подписал договор (СВ — tugallangan natija)" },
              { id: 'c', text: "Я буду подписывать договор" }
            ],
            correctId: 'b',
            explanation: {
              uz_lat: "Toʻgʻri! «Подписал» (СВ) — ish toʻliq tugaganini va natija borligini bildiradi.",
              uz_cyr: "Тўғри! «Подписал» (СВ) — иш тўлиқ тугаганини ва натижа борлигини билдиради.",
              tj: "Дуруст! «Подписал» (СВ) нишон медиҳад, ки кор пурра анҷом ёфтааст."
            }
          },
          {
            type: 'sentence_builder',
            question: {
              uz_lat: "«Biz hamkasblarimiz bilan loyihani muhokama qildik» gapini tuzing:",
              uz_cyr: "«Биз ҳамкасбларимиз билан лойиҳани муҳокама қилдик» гапини тузинг:",
              tj: "Ҷумлаи «Мо бо ҳамкоронамон лоиҳаро муҳокима кардем»-ро созед:"
            },
            words: ["коллегами.", "обсудили", "Мы", "проект", "с"],
            correctSentence: "Мы обсудили проект с коллегами.",
            explanation: {
              uz_lat: "«с коллегами» — Instrumental (Qurol/Birgalik kelishigi: kim bilan?).",
              uz_cyr: "«с коллегами» — Творительный падеж (ким билан?).",
              tj: "«с коллегами» — падежи восита (бо кӣ?)."
            }
          }
        ]
      },
      {
        id: 'b1-2',
        xp: 80,
        title: {
          uz_lat: "2-dars: Barcha 6 ta kelishik bitta jumlada",
          uz_cyr: "2-дарс: Барча 6 та келишик битта жумлада",
          tj: "Дарси 2: Ҳамаи 6 падеж дар як ҷумла"
        },
        grammarBridge: {
          uz_lat: "Oʻzbek tilida kelishik qoʻshimchalari soʻz oxiriga ulanadi (-ning, -ga, -ni, -da, -dan). Rus tilida esa soʻz oxiri (tugallanma) va old koʻmakchilar oʻzgaradi.",
          uz_cyr: "Ўзбек тилида келишик қўшимчалари сўз охирига уланади (-нинг, -га, -ни, -да). Рус тилида эса қўшимча ва предлоглар ўзгаради.",
          tj: "Дар тоҷикӣ падежҳо бо пешояндҳо (аз, ба, дар, бо) ифода мешаванд, дар русӣ бошад ҳам пешоянд ва ҳам анҷомаи калима дигар мешавад."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Rangli kelishiklarni yoqing va har bir soʻzning kelishigini koʻring:",
              uz_cyr: "Рангли келишикларни ёқинг ва ҳар бир сўзнинг келишигини кўринг:",
              tj: "Рангҳои падежҳоро фаъол кунед ва падежи ҳар калимаро бинед:"
            },
            russianText: "Студент подарил другу интересную книгу о культуре России",
            tokens: [
              { text: "Студент", case: "nom" },
              { text: "подарил" },
              { text: "другу", case: "dat" },
              { text: "интересную книгу", case: "acc" },
              { text: "о культуре", case: "pre" },
              { text: "России", case: "gen" }
            ],
            translation: {
              uz_lat: "Talaba doʻstiga Rossiya madaniyati haqida qiziqarli kitob sovgʻa qildi",
              uz_cyr: "Талаба дўстига Россия маданияти ҳақида қизиқарли китоб совға қилди",
              tj: "Донишҷӯ ба дӯсташ дар бораи фарҳанги Русия китоби шавқовар тӯҳфа кард"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "«Другу» (doʻstga — kimga?) soʻzi qaysi kelishikda turibdi?",
              uz_cyr: "«Другу» (дўстга — кимга?) сўзи қайси келишикда турибди?",
              tj: "Калимаи «другу» (ба дӯст — ба кӣ?) дар кадом падеж аст?"
            },
            options: [
              { id: 'a', text: "Дательный падеж (Кому? — Kimga?)" },
              { id: 'b', text: "Творительный падеж (Кем? — Kim bilan?)" },
              { id: 'c', text: "Именительный падеж (Кто? — Kim?)" }
            ],
            correctId: 'a',
            explanation: {
              uz_lat: "Toʻgʻri! «Кому? Чему?» (Kimga? Nimaga?) savoliga Дательный падеж javob beradi.",
              uz_cyr: "Тўғри! «Кому? Чему?» саволига Дательный падеж жавоб беради.",
              tj: "Дуруст! Ба саволи «Кому? Чему?» падежи равона (Дательный) ҷавоб медиҳад."
            }
          }
        ]
      },
      {
        id: 'b1-3',
        xp: 80,
        title: {
          uz_lat: "3-dars: Oʻz fikrini bildirish va Ish suhbati (B1)",
          uz_cyr: "3-дарс: Ўз фикрини билдириш ва Иш суҳбати (B1)",
          tj: "Дарси 3: Баёни фикр ва Мусоҳибаи корӣ (B1)"
        },
        grammarBridge: {
          uz_lat: "Oʻz fikringizni chiroyli boshlash uchun kirish soʻzlaridan foydalaning: «По-моему» (mening fikrimcha), «Я считаю, что» (men hisoblaymanki), «На мой взгляд» (mening nazarimda).",
          uz_cyr: "Ўз фикрингизни чиройли бошлаш учун кириш сўзларидан фойдаланинг: «По-моему», «Я считаю, что», «На мой взгляд».",
          tj: "Барои зебо оғоз кардани фикр аз калимаҳои туфайлӣ истифода баред: «По-моему» (ба фикри ман), «Я считаю, что» (ман чунин мешуморам, ки)."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Ish suhbatida oʻz ustunliklaringizni aytishni tinglang:",
              uz_cyr: "Иш суҳбатида ўз устунликларингизни айтишни тингланг:",
              tj: "Гуфтани бартариҳои худро дар мусоҳибаи корӣ гӯш кунед:"
            },
            russianText: "Я считаю, что мой опыт работы в команде поможет нашей компании",
            tokens: [
              { text: "Я считаю, что" },
              { text: "мой опыт", case: "nom" },
              { text: "работы", case: "gen" },
              { text: "в команде", case: "pre" },
              { text: "поможет" },
              { text: "нашей компании", case: "dat" }
            ],
            translation: {
              uz_lat: "Men hisoblaymanki, jamoada ishlash tajribam kompaniyamizga yordam beradi",
              uz_cyr: "Мен ҳисоблайманки, жамоада ишлаш тажрибам компаниямизга ёрдам беради",
              tj: "Ман чунин мешуморам, ки таҷрибаи кори дастаҷамъонаи ман ба ширкати мо кӯмак мекунад"
            }
          },
          {
            type: 'sentence_builder',
            question: {
              uz_lat: "«Mening fikrimcha, bu juda foydali taklif» gapini tuzing:",
              uz_cyr: "«Менинг фикримча, бу жуда фойдали таклиф» гапини тузинг:",
              tj: "Ҷумлаи «Ба фикри ман, ин пешниҳоди хеле муфид аст»-ро созед:"
            },
            words: ["предложение.", "очень", "По-моему,", "выгодное", "это"],
            correctSentence: "По-моему, это очень выгодное предложение.",
            explanation: {
              uz_lat: "«По-моему» kirish soʻzi doimo vergul bilan ajratiladi.",
              uz_cyr: "«По-моему» кириш сўзи доимо вергул билан ажратилади.",
              tj: "Калимаи туфайлии «По-моему» ҳамеша бо вергул ҷудо карда мешавад."
            }
          }
        ]
      },
      {
        id: 'b1-4',
        xp: 80,
        title: {
          uz_lat: "4-dars: Shart mayli (Если бы...) va Istaklar",
          uz_cyr: "4-дарс: Шарт майли (Если бы...) ва Истаклар",
          tj: "Дарси 4: Сиғаи шартӣ (Если бы...) ва Хоҳишҳо"
        },
        grammarBridge: {
          uz_lat: "«Agar ... boʻlganida edi» konstruksiyasi rus tilida «Если бы + oʻtgan zamon feʼli» bilan yasaladi: «Если бы я знал...» (Agar bilganimda edi...).",
          uz_cyr: "«Агар ... бўлганида эди» конструкцияси рус тилида «Если бы + ўтган замон феъли» билан ясалади.",
          tj: "Сохтори «Агар ... мебуд» дар русӣ бо «Если бы + феъли замони гузашта» сохта мешавад: «Если бы я знал...»."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Xushmuomala iltimos va shart gapni tinglang:",
              uz_cyr: "Хушмуомала илтимос ва шарт гапни тингланг:",
              tj: "Хоҳиши хушмуомилагӣ ва ҷумлаи шартиро гӯш кунед:"
            },
            russianText: "Если бы у меня было больше времени, я бы выучил ещё один язык",
            tokens: [
              { text: "Если бы у" },
              { text: "меня", case: "gen" },
              { text: "было больше" },
              { text: "времени,", case: "gen" },
              { text: "я бы выучил ещё" },
              { text: "один язык", case: "acc" }
            ],
            translation: {
              uz_lat: "Agar menda koʻproq vaqt boʻlganida edi, yana bitta tilni oʻrgangan boʻlardim",
              uz_cyr: "Агар менда кўпроқ вақт бўлганида эди, яна битта тилни ўрганган бўлардим",
              tj: "Агар ман вақти бештар медоштам, боз як забони дигарро меомӯхтам"
            }
          },
          {
            type: 'fill_blank',
            question: {
              uz_lat: "«Men siz bilan maslahatlashmoqchi edim» (Я х о т е л _ ы):",
              uz_cyr: "«Мен сиз билан маслаҳатлашмоқчи эдим»:",
              tj: "«Ман мехостам бо шумо маслиҳат кунам»:"
            },
            sentenceBefore: "Я хотел ",
            sentenceAfter: " посоветоваться с вами по поводу договора.",
            correctAnswer: "бы",
            explanation: {
              uz_lat: "«Я хотел бы» — «Men xohlardim» (juda madaniyatli va yumshoq shakl).",
              uz_cyr: "«Я хотел бы» — «Мен хоҳлардим» (жуда маданиятли шакл).",
              tj: "«Я хотел бы» — «Ман мехостам» (шакли бисёр хушмуомилагӣ)."
            }
          }
        ]
      }
    ]
  },
  {
    id: 'B2',
    level: 'B2',
    unlocked: true,
    color: 'from-rose-600 to-pink-600',
    title: {
      uz_lat: "B2: Sifatdosh, Ravishdosh va Biznes muzokaralar",
      uz_cyr: "B2: Сифатдош, Равишдош ва Бизнес музокаралар",
      tj: "B2: Сифати феълӣ, Феъли ҳол ва Музокироти тиҷоратӣ"
    },
    desc: {
      uz_lat: "Причастия, деепричастия, frazeologizmlar va professional rus tili.",
      uz_cyr: "Причастия, деепричастия, фразеологизмлар ва профессионал рус тили.",
      tj: "Причастия, деепричастия, ибораҳои рехта ва забони касбии русӣ."
    },
    lessons: [
      {
        id: 'b2-1',
        xp: 90,
        title: {
          uz_lat: "1-dars: Sifatdosh (Причастия) va Ishbilarmonlik muloqoti",
          uz_cyr: "1-дарс: Сифатдош (Причастия) ва Ишбилармонлик мулоқоти",
          tj: "Дарси 1: Сифати феълӣ (Причастия) ва Муоширати тиҷоратӣ"
        },
        grammarBridge: {
          uz_lat: "Oʻzbek tilidagi «-gan / -yotgan» qoʻshimchalari (ishlayotgan mutaxassis) rus tilida sifatdosh (работающий специалист) orqali yasaladi va ot bilan jins/kelishikda moslashadi.",
          uz_cyr: "Ўзбек тилидаги «-ган / -ётган» қўшимчалари (ишлаётган мутахассис) рус тилида сифатдош (работающий специалист) орқали ясалади.",
          tj: "Сифати феълии тоҷикӣ (мутахассиси коркунанда) дар русӣ бо «работающий специалист» ифода шуда, бо исм дар ҷинс ва падеж мувофиқат мекунад."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Muzokaralarda ishlatiladigan professional jumlani tinglang:",
              uz_cyr: "Музокараларда ишлатиладиган профессионал жумлани тингланг:",
              tj: "Ҷумлаи касбиро, ки дар музокирот истифода мешавад, гӯш кунед:"
            },
            russianText: "Мы заинтересованы в долгосрочном сотрудничестве с вашей компанией",
            tokens: [
              { text: "Мы заинтересованы" },
              { text: "в долгосрочном сотрудничестве", case: "pre" },
              { text: "с вашей компанией", case: "ins" }
            ],
            translation: {
              uz_lat: "Biz kompaniyangiz bilan uzoq muddatli hamkorlikdan manfaatdormiz",
              uz_cyr: "Биз компаниянгиз билан узоқ муддатли ҳамкорликдан манфаатдормиз",
              tj: "Мо ба ҳамкории дарозмуддат бо ширкати шумо ҳавасманд ҳастем"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "«Shartnomani imzolagan hamkor» birikmasini toʻgʻri toping:",
              uz_cyr: "«Шартномани имзолаган ҳамкор» бирикмасини тўғри топинг:",
              tj: "Ибораи «Шарике, ки шартномаро имзо кардааст»-ро дуруст интихоб кунед:"
            },
            options: [
              { id: 'a', text: "Партнёр, подписавший договор" },
              { id: 'b', text: "Партнёр, подписавшая договор" },
              { id: 'c', text: "Партнёр, подписавшее договор" }
            ],
            correctId: 'a',
            explanation: {
              uz_lat: "«Партнёр» — erkak jinsi (мужской род), shuning uchun «-вший» qoʻshimchali sifatdosh tanlanadi.",
              uz_cyr: "«Партнёр» — эркак жинси, шунинг учун «-вший» қўшимчали сифатдош танланади.",
              tj: "«Партнёр» — ҷинси мардона аст, бинобар ин «подписавший» интихоб мешавад."
            }
          }
        ]
      },
      {
        id: 'b2-2',
        xp: 90,
        title: {
          uz_lat: "2-dars: Ravishdosh (Деепричастия) — «-ib / -gach» shakllari",
          uz_cyr: "2-дарс: Равишдош (Деепричастия) — «-иб / -гач» шакллари",
          tj: "Дарси 2: Феъли ҳол (Деепричастия) — шаклҳои «-а» ва «-да»"
        },
        grammarBridge: {
          uz_lat: "Oʻzbek tilidagi «oʻqib chiqib» yoki «tayyorlanib» shakllari rus tilida деепричастие (прочитав, подготовившись) orqali beriladi va nutqni juda ixcham qiladi.",
          uz_cyr: "Ўзбек тилидаги «ўқиб чиқиб» шакллари рус тилида деепричастие (прочитав) орқали берилади.",
          tj: "Феъли ҳоли тоҷикӣ (хонда баромада, омода шуда) дар русӣ бо деепричастие (прочитав, подготовившись) ифода мешавад."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Ravishdoshli murakkab gapni tinglang:",
              uz_cyr: "Равишдошли мураккаб гапни тингланг:",
              tj: "Ҷумлаи мураккабро бо феъли ҳол гӯш кунед:"
            },
            russianText: "Внимательно изучив все условия, мы приняли окончательное решение",
            tokens: [
              { text: "Внимательно изучив" },
              { text: "все условия,", case: "acc" },
              { text: "мы приняли" },
              { text: "окончательное решение", case: "acc" }
            ],
            translation: {
              uz_lat: "Barcha shartlarni diqqat bilan oʻrganib chiqib, biz yakuniy qarorga keldik",
              uz_cyr: "Барча шартларни диққат билан ўрганиб чиқиб, биз якуний қарорга келдик",
              tj: "Ҳамаи шартҳоро бодиққат омӯхта, мо қарори ниҳоӣ қабул кардем"
            }
          },
          {
            type: 'sentence_builder',
            question: {
              uz_lat: "«Uydan chiqib, u telefonini unutib qoʻydi» gapini tuzing:",
              uz_cyr: "«Уйдан чиқиб, у телефонини унутиб қўйди» гапини тузинг:",
              tj: "Ҷумлаи «Аз хона баромада, ӯ телефонашро фаромӯш кард»-ро созед:"
            },
            words: ["телефон.", "дома,", "он", "Выйдя", "забыл", "из"],
            correctSentence: "Выйдя из дома, он забыл телефон.",
            explanation: {
              uz_lat: "«Выйдя» — «выходить» feʼlidan yasalgan ravishdosh.",
              uz_cyr: "«Выйдя» — «выходить» феълидан ясалган равишдош.",
              tj: "«Выйдя» — феъли ҳол аз феъли «выходить»."
            }
          }
        ]
      },
      {
        id: 'b2-3',
        xp: 90,
        title: {
          uz_lat: "3-dars: Jonli rus frazeologizmlari va Iboralar",
          uz_cyr: "3-дарс: Жонли рус фразеологизмлари ва Иборалар",
          tj: "Дарси 3: Ибораҳои рехта ва Фразеологизмҳои русӣ"
        },
        grammarBridge: {
          uz_lat: "Ona tilida soʻzlashuvchilarni tushunish uchun koʻchma maʼnoli iboralarni bilish muhim: «держать руку на пульсе» (vaziyatni nazoratda ushlab turish), «найти общий язык» (til topishmoq).",
          uz_cyr: "Она тилида сўзлашувчиларни тушуниш учун кўчма маъноли ибораларни билиш муҳим: «найти общий язык» (тил топишмоқ).",
          tj: "Барои фаҳмидани соҳибзабонон донистани ибораҳои рехта муҳим аст: «найти общий язык» (забон ёфтан)."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Jonli muloqotda koʻp uchraydigan frazeologizmni tinglang:",
              uz_cyr: "Жонли мулоқотда кўп учрайдиган фразеологизмни тингланг:",
              tj: "Фразеологизмеро, ки дар муоширати зинда бисёр меояд, гӯш кунед:"
            },
            russianText: "Мы сразу нашли общий язык с новыми коллегами и быстро закрыли проект",
            tokens: [
              { text: "Мы сразу нашли" },
              { text: "общий язык", case: "acc" },
              { text: "с новыми коллегами", case: "ins" },
              { text: "и быстро закрыли" },
              { text: "проект", case: "acc" }
            ],
            translation: {
              uz_lat: "Biz yangi hamkasblar bilan darhol til topishdik va loyihani tez yakunladik",
              uz_cyr: "Биз янги ҳамкасблар билан дарҳол тил топишдик ва лойиҳани тез якунладик",
              tj: "Мо дарҳол бо ҳамкорони нав забон ёфтем ва лоиҳаро зуд ба анҷом расондем"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "«Держать слово» iborasi nimani anglatadi?",
              uz_cyr: "«Держать слово» ибораси нимани англатади?",
              tj: "Ибораи «Держать слово» чӣ маъно дорад?"
            },
            options: [
              { id: 'a', text: "Vaʼdasining ustidan chiqish (Ба ваъда вафо кардан)" },
              { id: 'b', text: "Umuman gapirmaslik (Умуман гап назадан)" },
              { id: 'c', text: "Soʻzlarni yodlash (Калимаҳоро аз ёд кардан)" }
            ],
            correctId: 'a',
            explanation: {
              uz_lat: "Toʻgʻri! «Держать слово» — bergan vaʼdasini bajarish demakdir.",
              uz_cyr: "Тўғри! «Держать слово» — берган ваъдасини бажариш демакдир.",
              tj: "Дуруст! «Держать слово» маънои ба ваъдаи худ вафо карданро дорад."
            }
          }
        ]
      },
      {
        id: 'b2-4',
        xp: 90,
        title: {
          uz_lat: "4-dars: Rasmiy xatlar va Elektron yozishmalar etikasi",
          uz_cyr: "4-дарс: Расмий хатлар ва Электрон ёзишмалар этикаси",
          tj: "Дарси 4: Номаҳои расмӣ ва Одоби мукотибаи электронӣ"
        },
        grammarBridge: {
          uz_lat: "Rasmiy xatlarda murojaat «Уважаемый / Уважаемая + Ism-sharif» bilan boshlanadi, yakunda esa «С уважением, ...» (Hurmat bilan, ...) yoziladi.",
          uz_cyr: "Расмий хатларда мурожаат «Уважаемый / Уважаемая» билан бошланади, якунда эса «С уважением, ...» ёзилади.",
          tj: "Дар номаҳои расмӣ муроҷиат бо «Уважаемый / Уважаемая» оғоз шуда, дар охир «С уважением, ...» (Бо эҳтиром, ...) навишта мешавад."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Rasmiy elektron xat namunasini tinglang:",
              uz_cyr: "Расмий электрон хат намунасини тингланг:",
              tj: "Намунаи номаи расмии электрониро гӯш кунед:"
            },
            russianText: "Направляю вам обновлённую презентацию проекта во вложении. С уважением, Азиз",
            tokens: [
              { text: "Направляю" },
              { text: "вам", case: "dat" },
              { text: "обновлённую презентацию", case: "acc" },
              { text: "проекта", case: "gen" },
              { text: "во вложении.", case: "pre" },
              { text: "С уважением,", case: "ins" },
              { text: "Азиз", case: "nom" }
            ],
            translation: {
              uz_lat: "Ilovada loyihaning yangilangan taqdimotini sizga yuboryapman. Hurmat bilan, Aziz",
              uz_cyr: "Иловада лойиҳанинг янгиланган тақдимотини сизга юборяпман. Ҳурмат билан, Азиз",
              tj: "Дар замима муаррифии навшудаи лоиҳаро ба шумо мефиристам. Бо эҳтиром, Азиз"
            }
          },
          {
            type: 'fill_blank',
            question: {
              uz_lat: "Xat yakunidagi iborani toʻldiring (С у в а ж е н и _ м):",
              uz_cyr: "Хат якунидаги иборани тўлдиринг:",
              tj: "Ибораи анҷоми номаро пур кунед:"
            },
            sentenceBefore: "Благодарим за сотрудничество. С ",
            sentenceAfter: ", отдел кадров.",
            correctAnswer: "уважением",
            explanation: {
              uz_lat: "«С уважением» — Творительный падеж (Hurmat bilan).",
              uz_cyr: "«С уважением» — Творительный падеж (Ҳурмат билан).",
              tj: "«С уважением» — падежи восита (Бо эҳтиром)."
            }
          }
        ]
      }
    ]
  },
  {
    id: 'C1',
    level: 'C1',
    unlocked: true,
    color: 'from-slate-800 to-indigo-950',
    title: {
      uz_lat: "C1: Akademik, Yuridik va Ona tili darajasi",
      uz_cyr: "C1: Академик, Юридик ва Она тили даражаси",
      tj: "C1: Забони академӣ, ҳуқуқӣ ва сатҳи соҳибзабон"
    },
    desc: {
      uz_lat: "ТРКИ-3 (C1) tayyorgarlik, murakkab uslubiyat, adabiyot va nozik maʼno qirralari.",
      uz_cyr: "ТРКИ-3 (C1) тайёргарлик, мураккаб услубият, адабиёт ва нозик маъно қирралари.",
      tj: "Омодагӣ ба ТРКИ-3 (C1), услубшиносии мураккаб, адабиёт ва нозукиҳои маъно."
    },
    lessons: [
      {
        id: 'c1-1',
        xp: 120,
        title: {
          uz_lat: "1-dars: Rasmiy-yuridik uslub va C1 konstruksiyalari",
          uz_cyr: "1-дарс: Расмий-юридик услуб ва C1 конструкциялари",
          tj: "Дарси 1: Услуби расмӣ-ҳуқуқӣ ва сохторҳои C1"
        },
        grammarBridge: {
          uz_lat: "C1 darajasida oddiy bogʻlovchilar (потому что, если) oʻrniga rasmiy va akademik konstruksiyalar ishlatiladi: «в связи с тем, что», «при условии соблюдения», «независимо от обстоятельств».",
          uz_cyr: "C1 даражасида оддий боғловчилар (потому что, если) ўрнига расмий ва академик конструкциялар ишлатилади: «в связи с тем, что», «при условии соблюдения».",
          tj: "Дар сатҳи C1 ба ҷои пайвандакҳои оддӣ (потому что, если) сохторҳои расмӣ ва академӣ истифода мешаванд: «в связи с тем, что», «при условии соблюдения»."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Yuridik va akademik nutq namunasini tinglang:",
              uz_cyr: "Юридик ва академик нутқ намунасини тингланг:",
              tj: "Намунаи нутқи ҳуқуқӣ ва академиро гӯш кунед:"
            },
            russianText: "Настоящее соглашение вступает в силу с момента его подписания обеими сторонами",
            tokens: [
              { text: "Настоящее соглашение", case: "nom" },
              { text: "вступает" },
              { text: "в силу", case: "acc" },
              { text: "с момента", case: "gen" },
              { text: "его подписания", case: "gen" },
              { text: "обеими сторонами", case: "ins" }
            ],
            translation: {
              uz_lat: "Ushbu bitim har ikki tomon imzolagan paytdan boshlab kuchga kiradi",
              uz_cyr: "Ушбу битим ҳар икки томон имзолаган пайтдан бошлаб кучга киради",
              tj: "Созишномаи мазкур аз лаҳзаи имзо шудани он аз ҷониби ҳар ду тараф эътибор пайдо мекунад"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "«Shartlarga rioya qilingan taqdirda» iborasining C1 rasmiy ekvivalenti qaysi?",
              uz_cyr: "«Шартларга риоя қилинган тақдирда» иборасининг C1 расмий эквиваленти қайси?",
              tj: "Муодили расмии C1 барои ибораи «Дар сурати риояи шартҳо» кадом аст?"
            },
            options: [
              { id: 'a', text: "При условии соблюдения всех требований (Genitive)" },
              { id: 'b', text: "Если соблюдать все требования" },
              { id: 'c', text: "Когда все требования соблюдены" }
            ],
            correctId: 'a',
            explanation: {
              uz_lat: "«При условии + Genitive (соблюдения)» — rasmiy hujjatlar va C1 darajasining asosiy belgisi.",
              uz_cyr: "«При условии + Родительный падеж (соблюдения)» — расмий ҳужжатлар ва C1 даражасининг асосий белгиси.",
              tj: "«При условии + падежи соҳибӣ (соблюдения)» — нишонаи асосии ҳуҷҷатҳои расмӣ ва сатҳи C1."
            }
          }
        ]
      },
      {
        id: 'c1-2',
        xp: 120,
        title: {
          uz_lat: "2-dars: Nozik maʼno qirralari va Paronimlar (ТРКИ-3)",
          uz_cyr: "2-дарс: Нозик маъно қирралари ва Паронимлар (ТРКИ-3)",
          tj: "Дарси 2: Нозукиҳои маъно ва Паронимҳо (ТРКИ-3)"
        },
        grammarBridge: {
          uz_lat: "C1 imtihonida koʻrinishi oʻxshash, lekin maʼnosi har xil soʻzlar (paronimlar) koʻp tushadi: «эффективный» (samarali) vs «эффектный» (taʼsirli/koʻrkam); «экономичный» (tejamkor) vs «экономический» (iqtisodiy).",
          uz_cyr: "C1 имтиҳонида паронимлар кўп тушади: «эффективный» (самарали) vs «эффектный» (таъсирли); «экономичный» (тежамкор) vs «экономический» (иқтисодий).",
          tj: "Дар имтиҳони C1 паронимҳо бисёр меоянд: «эффективный» (самаранок) vs «эффектный» (ҷолиб); «экономичный» (сарфакор) vs «экономический» (иқтисодӣ)."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Paronimlarni kontekstda farqlashni tinglang:",
              uz_cyr: "Паронимларни контекстда фарқлашни тингланг:",
              tj: "Фарқ кардани паронимҳоро дар матн гӯш кунед:"
            },
            russianText: "Экономический рост страны требует внедрения эффективных технологий",
            tokens: [
              { text: "Экономический рост", case: "nom" },
              { text: "страны", case: "gen" },
              { text: "требует" },
              { text: "внедрения", case: "gen" },
              { text: "эффективных технологий", case: "gen" }
            ],
            translation: {
              uz_lat: "Mamlakatning iqtisodiy oʻsishi samarali texnologiyalarni joriy etishni talab qiladi",
              uz_cyr: "Мамлакатнинг иқтисодий ўсиши самарали технологияларни жорий этишни талаб қилади",
              tj: "Рушди иқтисодии кишвар ҷорӣ намудани технологияҳои самаранокро тақозо мекунад"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "«Samarali boshqaruv usuli» birikmasida qaysi sifat toʻgʻri?",
              uz_cyr: "«Самарали бошқарув усули» бирикмасида қайси сифат тўғри?",
              tj: "Дар ибораи «Усули самараноки идоракунӣ» кадом сифат дуруст аст?"
            },
            options: [
              { id: 'a', text: "Эффективный метод управления" },
              { id: 'b', text: "Эффектный метод управления" },
              { id: 'c', text: "Экономичный метод управления" }
            ],
            correctId: 'a',
            explanation: {
              uz_lat: "«Эффективный» — natija beruvchi, samarali. «Эффектный» esa tashqi koʻrinishi bilan hayratga soluvchi.",
              uz_cyr: "«Эффективный» — натижа берувчи, самарали.",
              tj: "«Эффективный» — натиҷабахш, самаранок."
            }
          }
        ]
      },
      {
        id: 'c1-3',
        xp: 120,
        title: {
          uz_lat: "3-dars: Akademik nutq, Ritorika va Argumentatsiya",
          uz_cyr: "3-дарс: Академик нутқ, Риторика ва Аргументация",
          tj: "Дарси 3: Нутқи академӣ, Риторика ва Далеловарӣ"
        },
        grammarBridge: {
          uz_lat: "Ilmiy va ommaviy chiqishlarda fikrlarni bogʻlash uchun C1 darajasidagi mantiqiy koʻpriklar: «Следовательно» (demak/binobarin), «Тем не менее» (shunga qaramay), «Вместе с тем» (shu bilan birga).",
          uz_cyr: "Илмий ва оммавий чиқишларда C1 даражасидаги мантиқий кўприклар: «Следовательно», «Тем не менее», «Вместе с тем».",
          tj: "Дар баромадҳои илмӣ пайвандҳои мантиқии сатҳи C1: «Следовательно» (бинобар ин), «Тем не менее» (бо вуҷуди ин), «Вместе с тем» (дар баробари ин)."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Akademik munozara jumlasini tinglang:",
              uz_cyr: "Академик мунозара жумласини тингланг:",
              tj: "Ҷумлаи баҳси академиро гӯш кунед:"
            },
            russianText: "Несмотря на очевидные трудности, исследование подтвердило нашу гипотезу",
            tokens: [
              { text: "Несмотря на" },
              { text: "очевидные трудности,", case: "acc" },
              { text: "исследование", case: "nom" },
              { text: "подтвердило" },
              { text: "нашу гипотезу", case: "acc" }
            ],
            translation: {
              uz_lat: "Yaqqol qiyinchiliklarga qaramay, tadqiqot bizning gipotezamizni tasdiqladi",
              uz_cyr: "Яққол қийинчиликларга қарамай, тадқиқот бизнинг гипотезамизни тасдиқлади",
              tj: "Сарфи назар аз душвориҳои ошкор, тадқиқот фарзияи моро тасдиқ кард"
            }
          },
          {
            type: 'sentence_builder',
            question: {
              uz_lat: "«Shunga qaramay, loyiha muvaffaqiyatli amalga oshirildi» gapini tuzing:",
              uz_cyr: "«Шунга қарамай, лойиҳа муваффақиятли амалга оширилди» гапини тузинг:",
              tj: "Ҷумлаи «Бо вуҷуди ин, лоиҳа бомуваффақият амалӣ карда шуд»-ро созед:"
            },
            words: ["проект", "менее,", "успешно", "Тем", "реализован.", "не", "был"],
            correctSentence: "Тем не менее, проект был успешно реализован.",
            explanation: {
              uz_lat: "«Тем не менее» — yuqori uslubdagi qarama-qarshilik bogʻlovchisi.",
              uz_cyr: "«Тем не менее» — юқори услубдаги қарама-қаршилик боғловчиси.",
              tj: "«Тем не менее» — пайвандаки хилофии услуби баланд."
            }
          }
        ]
      },
      {
        id: 'c1-4',
        xp: 120,
        title: {
          uz_lat: "4-dars: Rus adabiyoti, Kino va Madaniy kodlar",
          uz_cyr: "4-дарс: Рус адабиёти, Кино ва Маданий кодлар",
          tj: "Дарси 4: Адабиёти рус, Синамо ва Рамзҳои фарҳангӣ"
        },
        grammarBridge: {
          uz_lat: "C1 darajasida soʻzlashuvchi inson mashhur adabiy va kinematografik iboralarni (qanotli soʻzlarni) tabiiy tushunadi va oʻz nutqida qoʻllaydi.",
          uz_cyr: "C1 даражасида сўзлашувчи инсон машҳур адабий ва кинематографик ибораларни табиий тушунади.",
          tj: "Дар сатҳи C1 шахс ибораҳои машҳури адабӣ ва синамоиро ба осонӣ мефаҳмад ва дар нутқи худ истифода мебарад."
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Klassik adabiy uslub va metaforik nutqni tinglang:",
              uz_cyr: "Классик адабий услуб ва метафорик нутқни тингланг:",
              tj: "Услуби классикии адабӣ ва нутқи маҷозиро гӯш кунед:"
            },
            russianText: "Искусство чтения заключается в умении видеть смысл между строк",
            tokens: [
              { text: "Искусство", case: "nom" },
              { text: "чтения", case: "gen" },
              { text: "заключается" },
              { text: "в умении", case: "pre" },
              { text: "видеть" },
              { text: "смысл", case: "acc" },
              { text: "между строк", case: "gen" }
            ],
            translation: {
              uz_lat: "Mutolaa sanʼati — satrlar orasidagi yashirin maʼnoni koʻra bilish mahoratidir",
              uz_cyr: "Мутолаа санъати — сатрлар орасидаги яширин маънони кўра билиш маҳоратидир",
              tj: "Санъати мутолиа дар маҳорати дидани маъно дар байни сатрҳост"
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: "«Читать между строк» iborasi nimani bildiradi?",
              uz_cyr: "«Читать между строк» ибораси нимани билдиради?",
              tj: "Ибораи «Читать между строк» чӣ маъно дорад?"
            },
            options: [
              { id: 'a', text: "Ochiq aytilmagan yashirin maʼnoni tushunish" },
              { id: 'b', text: "Matnni juda tez oʻqib chiqish" },
              { id: 'c', text: "Faqat sarlavhalarni oʻqish" }
            ],
            correctId: 'a',
            explanation: {
              uz_lat: "Barakalla! «Читать между строк» — matn ortidagi nozik ishora va maʼnoni ilgʻash demakdir.",
              uz_cyr: "Баракалла! «Читать между строк» — матн ортидаги нозик ишора ва маънони илғаш демакдир.",
              tj: "Офарин! «Читать между строк» — фаҳмидани ишора ва маънои пинҳон дар паси матн."
            }
          }
        ]
      }
    ]
  }
];

// Expand each stage block (A0, A1, A2, B1, B2, C1) to 24 full interactive lessons
const EXTRA_LESSONS_BANK = {
  A0: [
    ["5-dars: «Ы» va «И» tovushlari farqi", "5-дарс: «Ы» ва «И» товушлари фарқи", "Дарси 5: Фарқи садоҳои «Ы» ва «И»", "Мы купили свежие фрукты и сыр", "Biz yangi mevalar va pishloq sotib oldik", "Биз янги мевалар ва пишлоқ сотиб олдик", "Мо меваҳои тару тоза ва панир харидем", "«Ы» tovushi tilni orqaga tortib, chuqurroq talaffuz qilinadi (сын — oʻgʻil, синий — koʻk).", "«Ы» товуши тилни орқага тортиб чуқурроқ талаффуз қилинади.", "Садои «Ы» забонро каме ба қафо кашида талаффуз мешавад (сын — писар)."],
    ["6-dars: «Э», «Е», «Ё», «Ю», «Я» unlilari", "6-дарс: «Э», «Е», «Ё», «Ю», «Я» унлилари", "Дарси 6: Садонокҳои «Э», «Е», «Ё», «Ю», «Я»", "Это моя новая светлая комната", "Bu mening yangi yorugʻ xonam", "Бу менинг янги ёруғ хонам", "Ин ҳуҷраи нави равшани ман аст", "«Ё» harfi har doim urgʻuli boʻladi va [yo] deb oʻqiladi (ещё, моё, всё).", "«Ё» ҳарфи ҳар доим урғули бўлади ва [ё] деб ўқилади.", "Ҳарфи «Ё» ҳамеша заданок аст ва [ё] хонда мешавад (ещё, моё, всё)."],
    ["7-dars: Jarangsizlashuv (Д→Т, Б→П, В→Ф)", "7-дарс: Жарангсизлашув (Д→Т, Б→П, В→Ф)", "Дарси 7: Беҷарангшавӣ (Д→Т, Б→П, В→Ф)", "Мой город очень красивый вечером", "Mening shahrim kechqurun juda chiroyli", "Менинг шаҳрим кечқурун жуда чиройли", "Шаҳри ман бегоҳӣ хеле зебо аст", "Soʻz oxiridagi jarangli undoshlar jarangsiz oʻqiladi: «город» [горат], «хлеб» [хлеп].", "Сўз охиридаги жарангли ундошлар жарангсиз ўқилади: «город» [горат].", "Ҳамсадоҳои ҷарангдор дар охири калима беҷаранг хонда мешаванд: «город» [горат]."],
    ["8-dars: «Г» harfining [В] boʻlib oʻqilishi", "8-дарс: «Г» ҳарфининг [В] бўлиб ўқилиши", "Дарси 8: Хондани ҳарфи «Г» мисли [В]", "Сегодня у меня много свободного времени", "Bugun menda boʻsh vaqt koʻp", "Бугун менда бўш вақт кўп", "Имрӯз ман вақти холии зиёд дорам", "«Сегодня» [сиводня] va «-ого/-его» qoʻshimchalarida «Г» harfi [В] deb talaffuz qilinadi!", "«Сегодня» ва «-ого/-его» қўшимчаларида «Г» ҳарфи [В] деб талаффуз қилинади!", "Дар калимаи «сегодня» [сиводня] ва анҷомаҳои «-ого/-его» ҳарфи «Г» мисли [В] хонда мешавад!"],
    ["9-dars: «ЧН» va «ЧТ» birikmalari (Что, Конечно)", "9-дарс: «ЧН» ва «ЧТ» бирикмалари", "Дарси 9: Таркибҳои «ЧН» ва «ЧТ»", "Конечно, я знаю, что нужно делать", "Albatta, nima qilish kerakligini bilaman", "Албатта, нима қилиш кераклигини биламан", "Албатта, ман медонам, ки чӣ кор кардан лозим аст", "«Что» [што] va «Конечно» [канешна] soʻzlarida «Ч» harfi [Ш] kabi talaffuz qilinadi.", "«Что» [што] ва «Конечно» [канешна] сўзларида «Ч» ҳарфи [Ш] каби ўқилади.", "Дар калимаҳои «что» [што] ва «конечно» [канешна] ҳарфи «Ч» мисли [Ш] талаффуз мешавад."],
    ["10-dars: Yumshoq undoshlar (Ть, Дь, Ль, Нь)", "10-дарс: Юмшоқ ундошлар (Ть, Дь, Ль, Нь)", "Дарси 10: Ҳамсадоҳои нарм (Ть, Дь, Ль, Нь)", "Я люблю пить горячий зелёный чай", "Men issiq koʻk choy ichishni yaxshi koʻraman", "Мен иссиқ кўк чой ичишни яхши кўраман", "Ман нӯшидани чойи кабуди гармро дӯст медорам", "«Пить» va «люблю» soʻzlarida «Ь» hamda «Ю» undoshlarni yumshatadi.", "«Пить» ва «люблю» сўзларида «Ь» ҳамда «Ю» ундошларни юмшатади.", "Дар калимаҳои «пить» ва «люблю» аломати «Ь» ва «Ю» ҳамсадоҳоро нарм мекунанд."],
    ["11-dars: «ТСЯ» va «ТЬСЯ» feʼllari talaffuzi", "11-дарс: «ТСЯ» ва «ТЬСЯ» феъллари талаффузи", "Дарси 11: Талаффузи феълҳои «ТСЯ» ва «ТЬСЯ»", "Мне нравится учиться в этом университете", "Menga bu universitetda oʻqish yoqadi", "Менга бу университетда ўқиш ёқади", "Ба ман таҳсил дар ин донишгоҳ маъқул аст", "Ikkala birikma ham [ца] (tsa) deb oʻqiladi: «нравится» [нравица], «учиться» [учица].", "Иккала бирикма ҳам [ца] деб ўқилади: «нравится» [нравица].", "Ҳар ду таркиб ҳам [ца] талаффуз мешаванд: «нравится» [нравица]."],
    ["12-dars: Old koʻmakchilarning qoʻshilib oʻqilishi", "12-дарс: Предлогларнинг қўшилиб ўқилиши", "Дарси 12: Якҷоя хондани пешояндҳо", "Мы работаем в офисе с утра до вечера", "Biz ofisda ertalabdan kechgacha ishlaymiz", "Биз офисда эрталабдан кечгача ишлаймиз", "Мо дар офис аз субҳ то бегоҳ кор мекунем", "«В офисе» [вофисе], «с утра» [сутра] — old koʻmakchi keyingi soʻzga qoʻshib oʻqiladi.", "«В офисе» [вофисе], «с утра» [сутра] қўшиб ўқилади.", "«В офисе» [вофисе], «с утра» [сутра] — пешоянд бо калимаи баъдӣ якҷоя хонда мешавад."],
    ["13-dars: Urgʻuli va urgʻusiz «Е» va «Я» (Иканье)", "13-дарс: Урғули ва урғусиз «Е» ва «Я»", "Дарси 13: «Е» ва «Я»-и заданок ва безада", "Вся моя семья приедет в сентябре", "Butun oilam sentyabr oyida keladi", "Бутун оилам сентябрь ойида келади", "Тамоми оилаам моҳи сентябр меояд", "Urgʻusiz «Е» va «Я» qisqa [и] kabi eshitiladi: «сентябрь» [синтябрь].", "Урғусиз «Е» ва «Я» қисқа [и] каби эшитилади.", "«Е» ва «Я»-и безада кӯтоҳ мисли [и] шунида мешаванд: «сентябрь» [синтябрь]."],
    ["14-dars: Savol intonatsiyasi (ИК-3)", "14-дарс: Савол интонацияси (ИК-3)", "Дарси 14: Оҳанги савол (ИК-3)", "Вы говорите по-русски? Это ваш билет?", "Siz ruscha gapirasizmi? Bu sizning chiptangizmi?", "Сиз русча гапирасизми? Бу сизнинг чиптангизми?", "Шумо ба русӣ гап мезанед? Ин чиптаи шумост?", "Oʻzbek va tojik tillaridagi «-mi / -мӣ» oʻrniga rus tilida urgʻuli soʻzda ohang koʻtariladi!", "Ўзбек тилидаги «-ми» ўрнига рус тилида урғули сўзда оҳанг кўтарилади!", "Ба ҷои ҳиссачаи «-мӣ»-и тоҷикӣ дар русӣ оҳанги овоз дар калимаи асосӣ баланд мешавад!"],
    ["15-dars: Qoʻsh undoshlar (СС, НН, ЛЛ, ММ)", "15-дарс: Қўш ундошлар (СС, НН, ЛЛ, ММ)", "Дарси 15: Ҳамсадоҳои дучанд (СС, НН, ЛЛ, ММ)", "Россия — большая страна, мы изучаем русский язык", "Rossiya — katta mamlakat, biz rus tilini oʻrganyapmiz", "Россия — катта мамлакат, биз рус тилини ўрганяпмиз", "Русия — кишвари бузург аст, мо забони русиро меомӯзем", "«Россия» va «русский» soʻzlarida ikkita «с» yoziladi.", "«Россия» ва «русский» сўзларида иккита «с» ёзилади.", "Дар калимаҳои «Россия» ва «русский» ду ҳарфи «с» навишта мешавад."],
    ["16-dars: Talaffuz qilinmaydigan undoshlar (СТН, ЗДН)", "16-дарс: Талаффуз қилинмайдиган ундошлар", "Дарси 16: Ҳамсадоҳои талаффузнашаванда", "Здравствуйте! Поздравляю вас с праздником!", "Assalomu alaykum! Sizni bayram bilan tabriklayman!", "Ассалому алайкум! Сизни байрам билан табриклайман!", "Ассалому алайкум! Шуморо бо ид табрик мекунам!", "«Здравствуйте» [здраствуйте] va «праздник» [празник] soʻzlarida oʻrtadagi «в» va «д» tushib qoladi.", "«Здравствуйте» ва «праздник» сўзларида ўртадаги «в» ва «д» тушиб қолади.", "Дар «здравствуйте» ва «праздник» ҳарфҳои «в» ва «д»-и мобайнӣ хонда намешаванд."],
    ["17-dars: «Ж» va «Ш» dan keyin «Е» va «Ё»", "17-дарс: «Ж» ва «Ш» дан кейин «Е» ва «Ё»", "Дарси 17: «Е» ва «Ё» пас аз «Ж» ва «Ш»", "Уже шесть часов вечера, пора идти домой", "Soat allaqachon olti boʻldi, uyga ketish vaqti boʻldi", "Соат аллақачон олти бўлди, уйга кетиш вақти бўлди", "Аллакай соати шаши бегоҳ шуд, вақти ба хона рафтан аст", "«Уже» [ужэ] va «шесть» [шэсть] soʻzlarida «Е» qattiq [Э] kabi oʻqiladi.", "«Уже» [ужэ] ва «шесть» [шэсть] сўзларида «Е» қаттиқ [Э] каби ўқилади.", "Дар «уже» [ужэ] ва «шесть» [шэсть] ҳарфи «Е» сахт мисли [Э] хонда мешавад."],
    ["18-dars: Sonlarning toʻgʻri talaffuzi (11–19)", "18-дарс: Сонларнинг тўғри талаффузи (11–19)", "Дарси 18: Талаффузи дурусти шумораҳо (11–19)", "Мне девятнадцать лет, а брату пятнадцать", "Mening yoshim oʻn toʻqqizda, ukamniki oʻn beshda", "Менинг ёшим ўн тўққизда, укамники ўн бешда", "Ман нуздаҳсола ҳастам, бародарам понздаҳсола", "11 dan 19 gacha sonlarda «-дцать» qoʻshimchasi [цать] deb oʻqiladi.", "11 дан 19 гача сонларда «-дцать» қўшимчаси [цать] деб ўқилади.", "Дар шумораҳои аз 11 то 19 пасванди «-дцать» [цать] талаффуз мешавад."],
    ["19-dars: Ruscha ism-sharif (Отчество) tizimi", "19-дарс: Русча исм-шариф (Отчество) тизими", "Дарси 19: Низоми ному насаб ва номи падар (Отчество)", "Нашего директора зовут Алексей Иванович", "Direktorimizning ismi Aleksey Ivanovich", "Директоримизнинг исми Алексей Иванович", "Номи директори мо Алексей Иванович аст", "Rasmiy murojaatda Ism + Otasining ismi (-ович/-евич erkaklar uchun, -овна/-евна ayollar uchun) ishlatiladi.", "Расмий мурожаатда Исм + Отасининг исми ишлатилади.", "Дар муроҷиати расмӣ Ном + Номи падар (-ович/-овна) истифода мешавад."],
    ["20-dars: Koʻcha va manzillarni toʻgʻri oʻqish", "20-дарс: Кўча ва манзилларни тўғри ўқиш", "Дарси 20: Дуруст хондани кӯча ва суроғаҳо", "Я живу на улице Пушкина, дом десять, квартира пять", "Men Pushkin koʻchasi, 10-uy, 5-xonadonda yashayman", "Мен Пушкин кўчаси, 10-уй, 5-хонадонда яшайман", "Ман дар кӯчаи Пушкин, хонаи 10, ҳуҷраи 5 зиндагӣ мекунам", "Qisqartmalar: ул. (улица), д. (дом), кв. (квартира), корп. (корпус).", "Қисқартмалар: ул. (улица), д. (дом), кв. (квартира).", "Ихтисораҳо: ул. (улица), д. (дом), кв. (квартира)."],
    ["21-dars: Telefon raqamlarini aytish va tushunish", "21-дарс: Телефон рақамларини айтиш", "Дарси 21: Гуфтан ва фаҳмидани рақамҳои телефон", "Запишите мой номер телефона: восемь, девятьсот два", "Telefon raqamimni yozib oling: sakkiz, toʻqqiz yuz ikki", "Телефон рақамимни ёзиб олинг: саккиз, тўққиз юз икки", "Рақами телефони маро нависед: ҳашт, нӯҳсаду ду", "Rossiyada raqamlar odatda uchlik va ikkilik guruhlarda aytiladi (916 — девятьсот шестнадцать).", "Россияда рақамлар одатда учлик ва иккилик гуруҳларда айтилади.", "Дар Русия рақамҳо одатан сегона ва дугона гуфта мешаванд."],
    ["22-dars: Hafta kunlari va talaffuz qoidalari", "22-дарс: Ҳафта кунлари ва талаффуз қоидалари", "Дарси 22: Рӯзҳои ҳафта ва қоидаҳои талаффуз", "В понедельник и в среду у нас уроки русского языка", "Dushanba va chorshanba kunlari bizda rus tili darslari bor", "Душанба ва чоршанба кунлари бизда рус тили дарслари бор", "Рӯзҳои душанбе ва чоршанбе мо дарсҳои забони русӣ дорем", "Hafta kunlari kichik harf bilan yoziladi: понедельник, вторник, среда, четверг, пятница, суббота, воскресенье.", "Ҳафта кунлари кичик ҳарф билан ёзилади.", "Рӯзҳои ҳафта бо ҳарфи хурд навишта мешаванд."],
    ["23-dars: Oylar va fasllar (Времена года)", "23-дарс: Ойлар ва фасллар", "Дарси 23: Моҳҳо ва фаслҳои сол", "Зимой в Москве холодно, а летом тепло и солнечно", "Qishda Moskvada sovuq, yozda esa iliq va quyoshli", "Қишда Москвада совуқ, ёзда эса илиқ ва қуёшли", "Зимистон дар Маскав хунук, тобистон бошад гарм ва офтобӣ аст", "Fasllar: зима (зимой), весна (весной), лето (летом), осень (осенью).", "Фасллар: зима (зимой), весна (весной), лето (летом), осень (осенью).", "Фаслҳо: зима (зимой), весна (весной), лето (летом), осень (осенью)."],
    ["24-dars: A0 Yakuniy imtihon: Oʻqish va Talaffuz", "24-дарс: A0 Якуний имтиҳон: Ўқиш ва Талаффуз", "Дарси 24: Имтиҳони ниҳоии A0: Хондан ва Талаффуз", "Я умею читать и правильно говорить по-русски!", "Men rus tilida oʻqishni va toʻgʻri gapirishni bilaman!", "Мен рус тилида ўқишни ва тўғри гапиришни биламан!", "Ман ба забони русӣ хондан ва дуруст гап заданро метавонам!", "Tabriklaymiz! Siz A0 fonetika va alifbo bosqichini toʻliq oʻzlashtirdingiz.", "Табриклаймиз! Сиз A0 фонетика ва алифбо босқичини тўлиқ ўзлаштирдингиз.", "Табрик! Шумо марҳилаи алифбо ва фонетикаи A0-ро пурра аз худ кардед."]
  ],
  A1: [
    ["5-dars: Koʻplik shakli (Множественное число)", "5-дарс: Кўплик шакли", "Дарси 5: Шакли ҷамъи исмҳо", "Здесь лежат новые книги и важные документы", "Bu yerda yangi kitoblar va muhim hujjatlar yotibdi", "Бу ерда янги китоблар ва муҳим ҳужжатлар ётибди", "Дар ин ҷо китобҳои нав ва ҳуҷҷатҳои муҳим хобидаанд", "Oʻzbekchadagi «-lar» va tojikchadagi «-ҳо» oʻrniga rus tilida -Ы / -И qoʻshimchasi qoʻshiladi (книга → книги).", "Ўзбекчадаги «-лар» ўрнига рус тилида -Ы / -И қўшилади.", "Ба ҷои «-ҳо»-и тоҷикӣ дар русӣ -Ы / -И илова мешавад (книга → книги)."],
    ["6-dars: Sifatlarning jinsga moslashuvi (Какой? Какая?)", "6-дарс: Сифатларнинг жинсга мослашуви", "Дарси 6: Мувофиқати сифат бо ҷинс", "Это хороший телефон, удобная сумка и новое здание", "Bu yaxshi telefon, qulay sumka va yangi bino", "Бу яхши телефон, қулай сумка ва янги бино", "Ин телефони хуб, сумкаи бароҳат ва бинои нав аст", "Sifat oʻzi bogʻlangan otning jinsiga moslashadi: новый (он), новая (она), новое (оно).", "Сифат ўзи боғланган отнинг жинсига мослашади.", "Сифат ба ҷинси исм мувофиқ мешавад: новый (он), новая (она), новое (оно)."],
    ["7-dars: I-tuslanish feʼllari (Работать, знать, понимать)", "7-дарс: I-тусланиш феъллари", "Дарси 7: Тасрифи 1-уми феълҳо", "Я хорошо понимаю, когда вы говорите медленно", "Siz sekin gapirganingizda men yaxshi tushunaman", "Сиз секин гапирганингизда мен яхши тушунаман", "Вақте ки шумо оҳиста гап мезанед, ман хуб мефаҳмам", "Hozirgi zamonda: я понимаю, ты понимаешь, он понимает, мы понимаем, вы понимаете, они понимают.", "Ҳозирги замонда феъл шахс-сонда ўзгаради.", "Дар замони ҳозира феъл аз рӯи шахс ва шумора тасриф мешавад."],
    ["8-dars: II-tuslanish feʼllari (Говорить, помнить, любить)", "8-дарс: II-тусланиш феъллари", "Дарси 8: Тасрифи 2-уми феълҳо", "Мы говорим по-узбекски, по-таджикски и по-русски", "Biz oʻzbekcha, tojikcha va ruscha gapiramiz", "Биз ўзбекча, тожикча ва русча гапирамиз", "Мо ба ӯзбекӣ, тоҷикӣ ва русӣ гап мезанем", "II-tuslanishda -И- harfi ustunlik qiladi: говоришь, говорит, говорим, говорите, говорят.", "II-тусланишда -И- ҳарфи устунлик қилади.", "Дар тасрифи 2-юм ҳарфи -И- бартарӣ дорад: говоришь, говорит, говорят."],
    ["9-dars: Oʻtgan zamon (Прошедшее время: -Л, -ЛА, -ЛО, -ЛИ)", "9-дарс: Ўтган замон феъли", "Дарси 9: Замони гузаштаи феъл", "Вчера я работал, а сестра отдыхала дома", "Kecha men ishladim, singlim esa uyda dam oldi", "Кеча мен ишладим, синглим эса уйда дам олди", "Дирӯз ман кор кардам, хоҳарам бошад дар хона истироҳат кард", "Oʻtgan zamon eng oson zamon! Erkak jinsi uchun -Л (он работал), ayol jinsi uchun -ЛА (она работала).", "Ўтган замон энг осон замон: он работал, она работала.", "Замони гузашта хеле осон аст: он работал (ҷинси мардона), она работала (ҷинси занона)."],
    ["10-dars: Kelasi zamon (Будущее время: Я буду...)", "10-дарс: Келаси замон феъли", "Дарси 10: Замони ояндаи феъл", "Завтра я буду учить новые русские слова", "Ertaga men yangi ruscha soʻzlarni oʻrganaman", "Эртага мен янги русча сўзларни ўрганаман", "Пагоҳ ман калимаҳои нави русиро меомӯзам", "«Быть» feʼlini tuslab, yoniga feʼlning asosiy shaklini qoʻying: я буду работать, мы будем отдыхать.", "«Быть» феълини туслаб, ёнига феълнинг асосий шаклини қўйинг.", "Феъли «быть»-ро тасриф карда, шакли номуайяни феълро илова кунед: я буду работать."],
    ["11-dars: Qayerda? (Где? — Предложный падеж: В / НА)", "11-дарс: Қаерда? (Предложный падеж)", "Дарси 11: Дар куҷо? (Падежи пешояндӣ)", "Сейчас я на работе, а вечером буду в магазине", "Hozir men ishdaman, kechqurun esa doʻkonda boʻlaman", "Ҳозир мен ишдаман, кечқурун эса дўконда бўламан", "Ҳоло ман дар кор ҳастам, бегоҳ бошад дар мағоза мешавам", "Oʻzbekcha «-da» va tojikcha «дар» oʻrniga «в / на + -Е» ishlatiladi: в городе, на работе.", "Ўзбекча «-да» ўрнига «в / на + -Е» ишлатилади.", "Ба ҷои пешоянди «дар» сохтори «в / на + -Е» меояд: в городе, на работе."],
    ["12-dars: Vaqt va Soat necha boʻldi? (Который час?)", "12-дарс: Вақт ва Соат неча бўлди?", "Дарси 12: Вақт ва Соат чанд шуд?", "Сейчас ровно девять часов утра, пора на работу", "Hozir roppa-rosa ertalabki soat toʻqqiz, ishga borish vaqti", "Ҳозир роппа-роса эрталабки соат тўққиз", "Ҳоло расо соати нӯҳи субҳ аст, вақти ба кор рафтан шуд", "1 час, 2–4 часа, 5–20 часов (Koʻplik qaratqich kelishigi).", "1 час, 2–4 часа, 5–20 часов.", "1 час, 2–4 часа, 5–20 часов."],
    ["13-dars: Kafe va Restoranda buyurtma berish", "13-дарс: Кафе ва Ресторанда буюртма бериш", "Дарси 13: Фармоиш додан дар қаҳвахона", "Принесите, пожалуйста, плов, салат и чайник чая", "Iltimos, osh, salat va bir choynak choy olib keling", "Илтимос, ош, салат ва бир чойнак чой олиб келинг", "Лутфан, ош, хӯриш ва як чойник чой биёред", "«Принесите, пожалуйста...» — ofitsiantga murojaat qilishning eng madaniyatli shakli.", "«Принесите, пожалуйста...» — энг маданиятли шакл.", "«Принесите, пожалуйста...» — шакли беҳтарини муроҷиат ба пешхизмат."],
    ["14-dars: Transport va Yoʻnalish soʻrash", "14-дарс: Транспорт ва Йўналиш сўраш", "Дарси 14: Нақлиёт ва Пурсидани роҳ", "Скажите, пожалуйста, как доехать до станции метро?", "Ayting-chi, metro bekatigacha qanday yetib olsa boʻladi?", "Айтинг-чи, метро бекатигача қандай етиб олса бўлади?", "Гӯед лутфан, то истгоҳи метро чӣ тавр рафтан мумкин аст?", "«Доехать» (transportda yetib borish), «дойти» (piyoda yetib borish).", "«Доехать» (транспортда), «дойти» (пиёда).", "«Доехать» (бо нақлиёт), «дойти» (пиёда)."],
    ["15-dars: Kasblar va Ish joyi (Кто вы по профессии?)", "15-дарс: Касблар ва Иш жойи", "Дарси 15: Касбҳо ва Ҷои кор", "Я работаю инженером, а мой брат — программист", "Men muhandis boʻlib ishlayman, akam esa dasturchi", "Мен муҳандис бўлиб ишлайман, акам эса дастурчи", "Ман муҳандис шуда кор мекунам, бародарам бошад барномасоз", "«Работать + Творительный падеж (-ом/-ем)»: работать водителем, поваром, врачом.", "«Работать + Творительный падеж»: работать водителем.", "«Работать + падежи восита»: работать водителем, врачом."],
    ["16-dars: Kiyim-kechak va Ranglar (Одежда и цвета)", "16-дарс: Кийим-кечак ва Ранглар", "Дарси 16: Либос ва Рангҳо", "Мне нужна тёплая зимняя куртка и чёрные ботинки", "Menga issiq qishki kurtka va qora botinka kerak", "Менга иссиқ қишки куртка ва қора ботинка керак", "Ба ман курткаи гарми зимистона ва пойафзоли сиёҳ лозим аст", "«Мне нужен (он), нужна (она), нужно (оно), нужны (они)».", "«Мне нужен (он), нужна (она), нужно (оно), нужны (они)».", "«Мне нужен (он), нужна (она), нужно (оно), нужны (они)»."],
    ["17-dars: Ob-havo va Tabiat (Погода)", "17-дарс: Об-ҳаво ва Табиат", "Дарси 17: Обу ҳаво ва Табиат", "Сегодня на улице идёт дождь и дует сильный ветер", "Bugun koʻchada yomgʻir yogʻyapti va kuchli shamol esyapti", "Бугун кўчада ёмғир ёғяпти ва кучли шамол эсяпти", "Имрӯз дар берун борон меборад ва шамоли сахт мевазад", "Yomgʻir va qor rus tilida «yuradi»: «идёт дождь», «идёт снег»!", "Ёмғир ва қор рус тилида «юради»: «идёт дождь», «идёт снег»!", "Борон ва барф дар русӣ «меравад»: «идёт дождь», «идёт снег»!"],
    ["18-dars: Kimga? (Кому? — Дательный падеж)", "18-дарс: Кимга? (Дательный падеж)", "Дарси 18: Ба кӣ? (Падежи равона)", "Я позвонил маме и отправил сообщение другу", "Men onamga qoʻngʻiroq qildim va doʻstimga xabar yubordim", "Мен онамга қўнғироқ қилдим ва дўстимга хабар юбордим", "Ман ба модарам занг задам ва ба дӯстам паём фиристодам", "«Позвонить кому?» (Kimga qoʻngʻiroq qilish): позвонить брату, сестре, менеджеру.", "«Позвонить кому?»: позвонить брату, сестре.", "«Позвонить кому?»: позвонить брату, сестре."],
    ["19-dars: Nimani koʻryapman? (Винительный падеж)", "19-дарс: Нимани кўряпман? (Винительный падеж)", "Дарси 19: Чиро мебинам? (Падежи мафъулӣ)", "Я читаю интересную книгу и пью горячий кофе", "Men qiziqarli kitob oʻqiyapman va issiq qahva ichyapman", "Мен қизиқарли китоб ўқияпман ва иссиқ қаҳва ичяпман", "Ман китоби шавқовар мехонам ва қаҳваи гарм менӯшам", "Ayol jinsidagi -А/-Я qoʻshimchasi Tushum kelishigida -У/-Ю ga oʻzgaradi (книга → книгу).", "Аёл жинсидаги -А/-Я Тушум келишигида -У/-Ю га ўзгаради.", "Анҷомаи -А/-Я дар падежи мафъулӣ ба -У/-Ю табдил меёбад (книга → книгу)."],
    ["20-dars: Kim bilan? Nima bilan? (Творительный падеж)", "20-дарс: Ким билан? Нима билан? (Творительный падеж)", "Дарси 20: Бо кӣ? Бо чӣ? (Падежи восита)", "Я пью чай с лимоном и разговариваю с другом", "Men limonli choy ichyapman va doʻstim bilan gaplashyapman", "Мен лимонли чой ичяпман ва дўстим билан гаплашяпман", "Ман чой бо лимӯ менӯшам ва бо дӯстам сӯҳбат мекунам", "Oʻzbekchadagi «bilan» va tojikchadagi «бо» = «с + -ом/-ем/-ой».", "Ўзбекчадаги «билан» = «с + -ом/-ем/-ой».", "Пешоянди «бо» = «с + -ом/-ем/-ой»: с другом, с лимоном."],
    ["21-dars: Kimda nima yoʻq? (У меня нет + Родительный падеж)", "21-дарс: Кимда нима йўқ? (У меня нет)", "Дарси 21: Чӣ нест? (У меня нет + падежи соҳибӣ)", "Извините, у меня сейчас нет наличных денег", "Kechirasiz, menda hozir naqd pul yoʻq", "Кечирасиз, менда ҳозир нақд пул йўқ", "Бубахшед, ман ҳоло пули нақд надорам", "«Нет» soʻzidan keyin har doim Qaratqich kelishigi (Родительный падеж) keladi: нет времени, нет билета.", "«Нет» сўзидан кейин ҳар доим Родительный падеж келади.", "Пас аз калимаи «нет» ҳамеша падежи соҳибӣ меояд: нет времени, нет билета."],
    ["22-dars: Yoqtirish va Xohlash (Любить, нравиться, хотеть)", "22-дарс: Ёқтириш ва Хоҳлаш", "Дарси 22: Дӯст доштан ва Хостан", "Я хочу хорошо выучить русский язык и найти работу", "Men rus tilini yaxshi oʻrganishni va ish topishni xohlayman", "Мен рус тилини яхши ўрганишни ва иш топишни хоҳлайман", "Ман мехоҳам забони русиро хуб омӯзам ва кор ёбам", "«Я хочу + feʼl» (Men ...-moqchiman): я хочу купить, я хочу поехать.", "«Я хочу + феъл»: я хочу купить, я хочу поехать.", "«Я хочу + феъл»: я хочу купить, я хочу поехать."],
    ["23-dars: Mehmonxonada roʻyxatdan oʻtish", "23-дарс: Меҳмонхонада рўйхатдан ўтиш", "Дарси 23: Бақайдгирӣ дар меҳмонхона", "Я забронировал номер на три ночи на имя Каримов", "Men Karimov nomiga uch kechaga xona band qildim", "Мен Каримов номига уч кечага хона банд қилдим", "Ман ба номи Каримов барои се шаб ҳуҷра банд кардам", "«Забронировать номер» — xonani oldindan band qilish.", "«Забронировать номер» — хонани олдиндан банд қилиш.", "«Забронировать номер» — пешакӣ банд кардани ҳуҷра."],
    ["24-dars: A1 Yakuniy imtihon: Kundalik muloqot", "24-дарс: A1 Якуний имтиҳон", "Дарси 24: Имтиҳони ниҳоии A1", "Я свободно общаюсь на бытовые темы на русском языке!", "Men rus tilida maishiy mavzularda bemalol muloqot qilaman!", "Мен рус тилида маиший мавзуларда бемалол мулоқот қиламан!", "Ман ба забони русӣ дар мавзӯъҳои рӯзмарра озодона муошират мекунам!", "Ajoyib natija! Siz A1 darajasini yakunladingiz va A2 bosqichiga tayyorsiz.", "Ажойиб натижа! Сиз A1 даражасини якунладингиз.", "Натиҷаи олӣ! Шумо сатҳи A1-ро анҷом додед."]
  ],
  A2: [
    ["5-dars: Mehnat shartnomasi (Трудовой договор)", "5-дарс: Меҳнат шартномаси", "Дарси 5: Шартномаи меҳнатӣ", "Перед началом работы внимательно прочитайте трудовой договор", "Ish boshlashdan oldin mehnat shartnomasini diqqat bilan oʻqing", "Иш бошлашдан олдин меҳнат шартномасини диққат билан ўқинг", "Пеш аз оғози кор шартномаи меҳнатиро бодиққат хонед", "Rasmiy mehnat shartnomasi sizning oylik maoshingiz va huquqlaringizni himoya qiladi.", "Расмий меҳнат шартномаси ҳуқуқларингизни ҳимоя қилади.", "Шартномаи расмии меҳнатӣ ҳуқуқҳои шуморо ҳифз мекунад."],
    ["6-dars: Bank oʻtkazmalari va Komissiya", "6-дарс: Банк ўтказмалари", "Дарси 6: Интиқоли маблағҳои бонкӣ", "Мне нужно перевести деньги семье через мобильное приложение", "Men mobil ilova orqali oilamga pul oʻtkazishim kerak", "Мен мобил илова орқали оиламга пул ўтказишим керак", "Ман бояд тавассути замимаи мобилӣ ба оилаам пул фиристам", "«Перевести деньги кому?» (Дательный падеж): перевести маме, брату.", "«Перевести деньги кому?»: перевести маме, брату.", "«Перевести деньги кому?»: перевести маме, брату."],
    ["7-dars: Mobil aloqa va Internet tariflari", "7-дарс: Мобил алоқа ва Интернет", "Дарси 7: Алоқаи мобилӣ ва Интернет", "Подключите мне, пожалуйста, тариф с безлимитным интернетом", "Iltimos, menga cheksiz internetli tarifni ulab bering", "Илтимос, менга чексиз интернетли тарифни улаб беринг", "Лутфан, ба ман тарифи дорои интернети бемаҳдудро пайваст кунед", "SIM-karta olish uchun pasport va migratsiya kartasi talab qilinadi.", "SIM-карта олиш учун паспорт ва миграция картаси керак.", "Барои гирифтани симкорт шиноснома ва корти муҳоҷират лозим аст."],
    ["8-dars: Pochta va Posilka yuborish", "8-дарс: Почта ва Посилка юбориш", "Дарси 8: Почта ва Фиристодани баста", "Я хочу отправить посылку в Ташкент и заполнить бланк", "Men Toshkentga posilka yubormoqchiman va blankani toʻldirmoqchiman", "Мен Тошкентга посилка юбормоқчиман ва бланкани тўлдирмоқчиман", "Ман мехоҳам ба Душанбе баста фиристам ва варақаро пур кунам", "«Заполнить бланк» (blankani toʻldirish), «указать адрес отправителя» (joʻnatuvchi manzili).", "«Заполнить бланк» — бланкани тўлдириш.", "«Заполнить бланк» — пур кардани варақа."],
    ["9-dars: Sifatlarning qiyosiy darajasi (Дешевле, лучше, быстрее)", "9-дарс: Сифатларнинг қиёсий даражаси", "Дарси 9: Дараҷаи муқоисавии сифатҳо", "На метро доехать гораздо быстрее, чем на автобусе", "Metroda yetib borish avtobusga qaraganda ancha tezroq", "Метрода етиб бориш автобусга қараганда анча тезроқ", "Бо метро рафтан нисбат ба автобус хеле тезтар аст", "«Быстрый → быстрее» (tezroq), «дешёвый → дешевле» (arzonroq), «хороший → лучше» (yaxshiroq).", "«Быстрый → быстрее», «дешёвый → дешевле», «хороший → лучше».", "«Быстрый → быстрее» (тезтар), «дешёвый → дешевле» (арзонтар)."],
    ["10-dars: Sabab va Maqsad (Потому что vs Чтобы)", "10-дарс: Сабаб ва Мақсад", "Дарси 10: Сабаб ва Мақсад (Потому что vs Чтобы)", "Я учу русский язык, чтобы получить хорошую должность", "Men yaxshi lavozimga ega boʻlish uchun rus tilini oʻrganyapman", "Мен яхши лавозимга эга бўлиш учун рус тилини ўрганяпман", "Ман забони русиро меомӯзам, то ки вазифаи хуб гирам", "«Чтобы + infinitiv» = «...-ish uchun» maqsadni bildiradi!", "«Чтобы + инфинитив» = «...-иш учун» мақсадни билдиради!", "«Чтобы + масдар» = «барои он ки...» мақсадро ифода мекунад!"],
    ["11-dars: Old qoʻshimchali harakat feʼllari (Прийти, уйти, выйти)", "11-дарс: Олд қўшимчали ҳаракат феъллари", "Дарси 11: Феълҳои ҳаракат бо пешвандҳо", "Он пришёл на работу вовремя и ушёл ровно в шесть", "U ishga oʻz vaqtida keldi va roppa-rosa oltida ketdi", "У ишга ўз вақтида келди ва роппа-роса олтида кетди", "Ӯ ба кор сари вақт омад ва расо соати шаш рафт", "«При-» (kelish), «у-» (ketish), «вы-» (chiqish), «во-» (kirish).", "«При-» (келиш), «у-» (кетиш), «вы-» (чиқиш), «во-» (кириш).", "«При-» (омадан), «у-» (рафтан), «вы-» (баромадан), «во-» (даромадан)."],
    ["12-dars: Kiyim va Texnika taʼmiri / Xizmatlar", "12-дарс: Хизмат кўрсатиш маркази", "Дарси 12: Маркази хизматрасонӣ ва таъмир", "Сколько времени займёт ремонт экрана телефона?", "Telefon ekranini taʼmirlash qancha vaqt oladi?", "Телефон экранини таъмирлаш қанча вақт олади?", "Таъмири экрани телефон чанд вақт мегирад?", "«Сколько времени займёт...?» — «Qancha vaqt oladi?».", "«Сколько времени займёт...?» — «Қанча вақт олади?».", "«Сколько времени займёт...?» — «Чанд вақт мегирад?»."],
    ["13-dars: Favqulodda vaziyatlar va Xavfsizlik", "13-дарс: Фавқулодда вазиятлар", "Дарси 13: Ҳолатҳои фавқулодда ва Амният", "Единый номер экстренных служб в России — сто двенадцать", "Rossiyada favqulodda xizmatlarning yagona raqami — 112", "Россияда фавқулодда хизматларнинг ягона рақами — 112", "Рақами ягонаи хадамоти фавқулодда дар Русия — 112 аст", "101 — yongʻin xavfsizligi, 102 — politsiya, 103 — tez yordam, 112 — yagona raqam.", "101 — ёнғин, 102 — полиция, 103 — тез ёрдам, 112 — ягона рақам.", "101 — оташнишонӣ, 102 — полис, 103 — ёрии таъҷилӣ, 112 — рақами ягона."],
    ["14-dars: Doʻstlar bilan uchrashuv va Taklif", "14-дарс: Дўстлар билан учрашув", "Дарси 14: Вохӯрӣ бо дӯстон ва Даъват", "Давай встретимся в субботу возле центрального парка", "Kel, shanba kuni markaziy bogʻ yonida uchrashamiz", "Кел, шанба куни марказий боғ ёнида учрашамиз", "Биё, рӯзи шанбе дар назди боғи марказӣ вохӯрем", "«Давай + kelasi zamon» = «Kel, ...-amiz» (taklif qilish shakli).", "«Давай + келаси замон» = «Кел, ...-амиз».", "«Давай + замони оянда» = «Биё, ...-ем»."],
    ["15-dars: Oʻzlik olmoshlari (Себя, свой)", "15-дарс: Ўзлик олмошлари (Себя, свой)", "Дарси 15: Ҷонишинҳои нафсӣ (Себя, свой)", "Не забудьте взять с собой паспорт и оригинал чека", "Oʻzingiz bilan pasport va chekning aslini olishni unutmang", "Ўзингиз билан паспорт ва чекнинг аслини олишни унутманг", "Бо худ гирифтани шиноснома ва асли расидро фаромӯш накунед", "«Взять с собой» — «oʻzi bilan olmoq» (barcha shaxslar uchun bir xil!).", "«Взять с собой» — «ўзи билан олмоқ».", "«Взять с собой» — «бо худ гирифтан»."],
    ["16-dars: Kompyuter va Ofis atamalari", "16-дарс: Компьютер ва Офис атамалари", "Дарси 16: Истилоҳоти компютер ва офис", "Отправьте мне, пожалуйста, скан документа на электронную почту", "Iltimos, menga hujjat skanerini elektron pochtaga yuboring", "Илтимос, менга ҳужжат сканерини электрон почтага юборинг", "Лутфан, ба ман скани ҳуҷҷатро ба почтаи электронӣ фиристед", "«Распечатать» (chop etish), «отсканировать» (skanerlash), «подписать» (imzolash).", "«Распечатать», «отсканировать», «подписать».", "«Распечатать» (чоп кардан), «отсканировать» (скан кардан)."],
    ["17-dars: Restoran va Milliy taomlar haqida suhbat", "17-дарс: Миллий таомлар ҳақида суҳбат", "Дарси 17: Сӯҳбат дар бораи таомҳои миллӣ", "Узбекский и таджикский плов славятся своим неповторимым вкусом", "Oʻzbek va tojik oshi oʻzining takrorlanmas taʼmi bilan mashhur", "Ўзбек ва тожик оши ўзининг такрорланмас таъми билан машҳур", "Оши палови ӯзбекӣ ва тоҷикӣ бо таъми беназири худ машҳур аст", "«Славиться чем?» (Творительный падеж): славиться гостеприимством (mehmondoʻstligi bilan mashhur).", "«Славиться чем?»: славиться гостеприимством.", "«Славиться чем?»: славиться гостеприимством."],
    ["18-dars: Sport va Sogʻlom turmush tarzi", "18-дарс: Спорт ва Соғлом турмуш тарзи", "Дарси 18: Варзиш ва Тарзи ҳаёти солим", "По выходным мы играем в футбол и занимаемся спортом", "Dam olish kunlari biz futbol oʻynaymiz va sport bilan shugʻullanamiz", "Дам олиш кунлари биз футбол ўйнаймиз ва спорт билан шуғулланамиз", "Рӯзҳои истироҳат мо футбол бозӣ мекунем ва ба варзиш машғул мешавем", "«Играть во что?» (Accusative: в футбол), «заниматься чем?» (Instrumental: спортом).", "«Играть в футбол», «заниматься спортом».", "«Играть в футбол», «заниматься спортом»."],
    ["19-dars: Vokzal va Aeroportda (Билеты и рейсы)", "19-дарс: Вокзал ва Аэропортда", "Дарси 19: Дар истгоҳи роҳи оҳан ва Фурудгоҳ", "Регистрация на рейс в Самарканд начинается за три часа", "Samarqandga reys uchun roʻyxatdan oʻtish uch soat oldin boshlanadi", "Самарқандга рейс учун рўйхатдан ўтиш уч соат олдин бошланади", "Бақайдгирӣ барои парвоз ба Самарқанд се соат пеш оғоз мешавад", "«Посадочный талон» (chiqish taloni), «ручная кладь» (qoʻl yuki), «выход на посадку» (geyts).", "«Посадочный талон», «ручная кладь».", "«Посадочный талон», «ручная кладь»."],
    ["20-dars: Vaqt bogʻlovchilari (Когда, пока, после того как)", "20-дарс: Вақт боғловчилари", "Дарси 20: Пайвандакҳои замон", "После того как я закончу работу, я сразу позвоню тебе", "Ishni tugatganimdan soʻng, senga darhol qoʻngʻiroq qilaman", "Ишни тугатганимдан сўнг, сенга дарҳол қўнғироқ қиламан", "Пас аз он ки ман корро тамом кунам, фавран ба ту занг мезанам", "«После того как...» — «...-dan keyin».", "«После того как...» — «...-дан кейин».", "«После того как...» — «пас аз он ки...»."],
    ["21-dars: Koʻplikda Qaratqich kelishigi (Много друзей, мало времени)", "21-дарс: Кўпликда Қаратқич келишиги", "Дарси 21: Падежи соҳибӣ дар шакли ҷамъ", "В этом большом городе работает много наших земляков", "Bu katta shaharda koʻplab hamyurtlarimiz ishlaydi", "Бу катта шаҳарда кўплаб ҳамюртларимиз ишлайди", "Дар ин шаҳри бузург бисёр ҳамватанони мо кор мекунанд", "«Много / мало / несколько» soʻzlaridan keyin koʻplik Qaratqich kelishigi ishlatiladi.", "«Много / мало» сўзларидан кейин кўплик Родительный падеж ишлатилади.", "Пас аз «много / мало» шакли ҷамъи падежи соҳибӣ меояд."],
    ["22-dars: Mehnat huquqlari va Xavfsizlik texnikasi", "22-дарс: Меҳнат ҳуқуқлари ва Хавфсизлик", "Дарси 22: Ҳуқуқҳои меҳнатӣ ва Техникаи бехатарӣ", "На строительной площадке обязательно нужно носить каску", "Qurilish maydonchasida albatta kaska kiyish kerak", "Қурилиш майдончасида албатта каска кийиш керак", "Дар майдони сохтмон ҳатман кулоҳи муҳофизатӣ пӯшидан лозим аст", "«Обязательно нужно + infinitiv» — «albatta ... qilish kerak».", "«Обязательно нужно + инфинитив».", "«Обязательно нужно + масдар»."],
    ["23-dars: Rossiya tarixi va qonunchiligi asoslari (Imtihon)", "23-дарс: Россия тарихи ва қонунчилиги асослари", "Дарси 23: Асосҳои таърих ва қонунгузории Русия", "Столица Российской Федерации — Москва, государственный язык — русский", "Rossiya Federatsiyasining poytaxti — Moskva, davlat tili — rus tili", "Россия Федерациясининг пойтахти — Москва, давлат тили — рус тили", "Пойтахти Федератсияи Русия — Маскав, забони давлатӣ — русӣ аст", "Patent imtihonida uchta modul bor: rus tili, Rossiya tarixi va qonunchilik asoslari.", "Патент имтиҳонида учта модул бор.", "Дар имтиҳони патент се бахш ҳаст: забони русӣ, таърих ва қонунгузорӣ."],
    ["24-dars: A2 Yakuniy imtihon: Hayot va Ish", "24-дарс: A2 Якуний имтиҳон", "Дарси 24: Имтиҳони ниҳоии A2", "Я уверенно решаю все бытовые и рабочие вопросы на русском языке!", "Men rus tilida barcha maishiy va ish masalalarini ishonch bilan hal qilaman!", "Мен рус тилида барча маиший ва иш масалаларини ишонч билан ҳал қиламан!", "Ман ба забони русӣ ҳамаи масъалаҳои рӯзмарра ва кориро бо боварӣ ҳал мекунам!", "Tabriklaymiz! Siz A2 bazaviy darajasini muvaffaqiyatli yakunladingiz.", "Табриклаймиз! Сиз A2 базавий даражасини муваффақиятли якунладингиз.", "Табрик! Шумо сатҳи асосии A2-ро бомуваффақият анҷом додед."]
  ],
  B1: [
    ["5-dars: Kechirim soʻrash va Minnatdorchilik bildirish", "5-дарс: Кечирим сўраш ва Миннатдорчилик", "Дарси 5: Узрхоҳӣ ва Изҳори сипос", "Благодарю вас за своевременную помощь и поддержку", "Oʻz vaqtida koʻrsatgan yordamingiz va qoʻllab-quvvatlashingiz uchun minnatdorman", "Ўз вақтида кўрсатган ёрдамингиз учун миннатдорман", "Барои кӯмак ва дастгирии саривақтиатон аз шумо миннатдорам", "«Благодарить кого? за что?» (Accusative): благодарю вас за помощь.", "«Благодарить кого? за что?»: благодарю вас за помощь.", "«Благодарить кого? за что?»: благодарю вас за помощь."],
    ["6-dars: Aniq va noaniq olmoshlar (Кто-то, кто-нибудь)", "6-дарс: Ноаниқ олмошлар (Кто-то, кто-нибудь)", "Дарси 6: Ҷонишинҳои номуайян (Кто-то, кто-нибудь)", "Если кто-нибудь позвонит, передайте, что я вернусь через час", "Agar kimdir qoʻngʻiroq qilsa, bir soatdan keyin qaytishimni aytib qoʻying", "Агар кимдир қўнғироқ қилса, бир соатдан кейин қайтишимни айтиб қўйинг", "Агар касе занг занад, расонед, ки ман пас аз як соат бармегардам", "«-то» (aniq, lekin nomaʼlum fakt: кто-то пришёл), «-нибудь» (istalgan / shartli: кто-нибудь позвонит).", "«-то» (факт), «-нибудь» (шартли / савол).", "«-то» (воқеӣ), «-нибудь» (шартӣ / саволӣ)."],
    ["7-dars: Inkor olmoshlari (Никто, ничто, нигде, никогда)", "7-дарс: Инкор олмошлари", "Дарси 7: Ҷонишинҳои манфӣ", "Я никогда раньше не был в Санкт-Петербурге", "Men ilgari hech qachon Sankt-Peterburgda boʻlmaganman", "Мен илгари ҳеч қачон Санкт-Петербургда бўлмаганман", "Ман пештар ҳеч гоҳ дар Санкт-Петербург набудам", "Rus tilida ikki karra inkor ishlatiladi: «никогда НЕ был» (hech qachon boʻlmaganman).", "Рус тилида икки карра инкор ишлатилади: «никогда НЕ был».", "Дар русӣ инкори дучанд истифода мешавад: «никогда НЕ был»."],
    ["8-dars: «Который» nisbiy olmoshi bilan murakkab gaplar", "8-дарс: «Который» нисбий олмоши", "Дарси 8: Ҷумлаҳои мураккаб бо «который»", "Вот документ, который нужно подписать сегодня до пяти", "Mana bugun beshgacha imzolash kerak boʻlgan hujjat", "Мана бугун бешгача имзолаш керак бўлган ҳужжат", "Инак ҳуҷҷате, ки имрӯз то соати панҷ бояд имзо шавад", "«Который» oʻzidan oldingi ot bilan jins va sonda, oʻz gapidagi vazifasiga koʻra kelishikda moslashadi.", "«Который» от билан жинс ва сонда мослашади.", "«Который» бо исм дар ҷинс ва шумора мувофиқ мешавад."],
    ["9-dars: Majhul nisbat (Страдательный залог: Дом построен)", "9-дарс: Мажҳул нисбат", "Дарси 9: Сиғаи маҷҳул (Дом построен)", "Этот новый жилой комплекс был построен в прошлом году", "Ushbu yangi turar-joy majmuasi oʻtgan yili qurilgan", "Ушбу янги турар-жой мажмуаси ўтган йили қурилган", "Ин маҷмааи нави истиқоматӣ соли гузашта сохта шудааст", "Qisqa sifatdoshlar: построен (он), построена (она), построено (оно), построены (они).", "Қисқа сифатдошлар: построен, построена, построено, построены.", "Сифатҳои феълии кӯтоҳ: построен, построена, построено, построены."],
    ["10-dars: Koʻchirma va Oʻzlashtirma gap (Прямая и косвенная речь)", "10-дарс: Кўчирма ва Ўзлаштирма гап", "Дарси 10: Нутқи айнан ва мазмунан нақлшуда", "Менеджер сказал, что собеседование состоится завтра утром", "Menejer suhbat ertaga ertalab boʻlib oʻtishini aytdi", "Менежер суҳбат эртага эрталаб бўлиб ўтишини айтди", "Менеҷер гуфт, ки мусоҳиба пагоҳ субҳ баргузор мешавад", "Oʻzlashtirma gapda zamon oʻzgarmaydi! «Он сказал, что придёт» (Kelishini aytdi).", "Ўзлаштирма гапда замон ўзгармайди!", "Дар нутқи мазмунан нақлшуда замон дигар намешавад!"],
    ["11-dars: Shart va Toʻsiqsizlik (Несмотря на то что / Хотя)", "11-дарс: Тўсиқсизлик эргаш гаплари", "Дарси 11: Ҷумлаҳои хилофӣ (Хотя / Несмотря на)", "Хотя задача была сложной, мы выполнили её в срок", "Vazifa murakkab boʻlishiga qaramay, biz uni oʻz vaqtida bajardik", "Вазифа мураккаб бўлишига қарамай, биз уни ўз вақтида бажардик", "Гарчанде ки вазифа душвор буд, мо онро сари вақт иҷро кардем", "«Хотя» = «garchi / гарчанде ки».", "«Хотя» = «гарчи».", "«Хотя» = «гарчанде ки»."],
    ["12-dars: Ish yuritish va Rezyume yozish (Резюме)", "12-дарс: Резюме ёзиш қоидалари", "Дарси 12: Навиштани резюмеи касбӣ", "У меня пятилетний опыт работы в сфере логистики и продаж", "Menda logistika va savdo sohasida besh yillik ish tajribasi bor", "Менда логистика ва савдо соҳасида беш йиллик иш тажрибаси бор", "Ман дар соҳаи логистика ва фурӯш таҷрибаи панҷсола дорам", "«Опыт работы в сфере + Genitive»: в сфере строительства, медицины, IT.", "«Опыт работы в сфере + Родительный падеж».", "«Опыт работы в сфере + падежи соҳибӣ»."],
    ["13-dars: Yangiliklar va OAV tilini tushunish", "13-дарс: Янгиликлар ва ОАВ тили", "Дарси 13: Фаҳмидани забони ахбор ва ВАО", "По данным статистики, товарооборот между странами вырос", "Statistika maʼlumotlariga koʻra, mamlakatlar oʻrtasidagi tovar ayirboshlash oʻsdi", "Статистика маълумотларига кўра, товар айирбошлаш ўсди", "Тибқи маълумоти оморӣ, гардиши мол байни кишварҳо афзоиш ёфт", "«По данным...» (maʼlumotlariga koʻra), «по словам...» (soʻzlariga koʻra).", "«По данным...», «по словам...».", "«По данным...» (тибқи маълумот), «по словам...» (ба гуфтаи...)."],
    ["14-dars: Bahs-munozara va Rozilik/Rad etish", "14-дарс: Баҳс-мунозара ва Розилик", "Дарси 14: Мубоҳиса ва Розигӣ/Рад кардан", "Я полностью согласен с вашим мнением, это разумный подход", "Men sizning fikringizga toʻliq qoʻshilaman, bu oqilona yondashuv", "Мен сизнинг фикрингизга тўлиқ қўшиламан", "Ман бо фикри шумо пурра розӣ ҳастам, ин равиши оқилона аст", "«Я согласен (он) / согласна (она) с кем? с чем?» (Instrumental).", "«Я согласен / согласна с вами».", "«Я согласен / согласна бо шумо»."],
    ["15-dars: Old koʻmakchilarning nozik farqlari (Из-за, благодаря)", "15-дарс: Предлогларнинг нозик фарқлари", "Дарси 15: Фарқи нозуки пешояндҳо (Из-за, благодаря)", "Благодаря упорному труду он добился высоких результатов", "Tinimsiz mehnati tufayli u yuqori natijalarga erishdi", "Тинимсиз меҳнати туфайли у юқори натижаларга эришди", "Ба туфайли меҳнати пуршиддат ӯ ба натиҷаҳои баланд ноил гардид", "«Благодаря + Dative» (ijobiy sabab: tufayli), «из-за + Genitive» (salbiy sabab: tufayli/sababli).", "«Благодаря» (ижобий сабаб), «из-за» (салбий сабаб).", "«Благодаря» (сабаби мусбат), «из-за» (сабаби манфӣ)."],
    ["16-dars: Taʼlim va Universitet hayoti", "16-дарс: Таълим ва Университет ҳаёти", "Дарси 16: Таҳсил ва Ҳаёти донишгоҳӣ", "Студенты успешно сдали зимнюю сессию и защитили курсовые", "Talabalar qishki sessiyani muvaffaqiyatli topshirishdi va kurs ishlarini himoya qilishdi", "Талабалар қишки сессияни муваффақиятли топширишди", "Донишҷӯён имтиҳонҳои зимистонаро бомуваффақият супориданд", "«Поступить в университет» (oʻqishga kirish), «сдать экзамен» (imtihon topshirish).", "«Поступить в университет», «сдать экзамен».", "«Поступить в университет», «сдать экзамен»."],
    ["17-dars: Madaniyat, Teatr va Muzeylar", "17-дарс: Маданият, Театр ва Музейлар", "Дарси 17: Фарҳанг, Театр ва Осорхонаҳо", "В субботу мы посетили Третьяковскую галерею и Большой театр", "Shanba kuni biz Tretyakov galereyasi va Katta teatrga tashrif buyurdik", "Шанба куни биз Третьяков галереяси ва Катта театрга бордик", "Рӯзи шанбе мо ба галереяи Третяков ва Театри калон ташриф овардем", "«Посетить что?» (Accusative): посетить выставку, музей, концерт.", "«Посетить выставку, музей, концерт».", "«Посетить выставку, музей, концерт»."],
    ["18-dars: Sogʻliqni saqlash va Tibbiy sugʻurta (ДМС)", "18-дарс: Тиббий суғурта ва Саломатлик", "Дарси 18: Суғуртаи тиббӣ ва Тандурустӣ", "Полис добровольного медицинского страхования покрывает приём специалистов", "Ixtiyoriy tibbiy sugʻurta polisi mutaxassislar qabulini qoplaydi", "Ихтиёрий тиббий суғурта полиси мутахассислар қабулини қоплайди", "Полиси суғуртаи ихтиёрии тиббӣ қабули мутахассисонро мепӯшонад", "«Записаться на приём к врачу» (shifokor qabuliga yozilish).", "«Записаться на приём к врачу».", "«Записаться на приём к врачу»."],
    ["19-dars: Xizmat safari va Komandirovka", "19-дарс: Хизмат сафари (Командировка)", "Дарси 19: Сафари хизматӣ (Командировка)", "На следующей неделе меня отправляют в командировку в Казань", "Kelasi hafta meni Qozon shahriga xizmat safariga yuborishadi", "Келаси ҳафта мени Қозон шаҳрига хизмат сафарига юборишади", "Ҳафтаи оянда маро ба сафари хизматӣ ба Қазон мефиристанд", "«Отчёт о командировке» (xizmat safari hisoboti), «суточные» (kunlik xarajatlar).", "«Отчёт о командировке», «суточные».", "«Отчёт о командировке», «суточные»."],
    ["20-dars: Feʼllarning old qoʻshimchalari (Пере-, до-, за-, под-)", "20-дарс: Феълларнинг олд қўшимчалари", "Дарси 20: Пешвандҳои феълӣ (Пере-, до-, за-)", "Нам пришлось переделать презентацию и добавить новые графики", "Biz taqdimotni qayta ishlashimiz va yangi grafiklar qoʻshishimizga toʻgʻri keldi", "Биз тақдимотни қайта ишлашимизга тўғри келди", "Мо маҷбур шудем муаррифиро аз нав созем ва графикҳои нав илова кунем", "«Пере-» qoʻshimchasi ishni qayta bajarishni bildiradi: переделать, переписать, перезвонить.", "«Пере-» қўшимчаси ишни қайта бажаришни билдиради.", "Пешванди «пере-» аз нав иҷро кардани амалро нишон медиҳад."],
    ["21-dars: Koʻchmas mulk va Ipoteka / Ijara shartnomasi", "21-дарс: Ижара шартномаси нюанслари", "Дарси 21: Нозукиҳои шартномаи иҷора", "Перед передачей залога обязательно составьте опись имущества", "Garov pulini berishdan oldin albatta mol-mulk roʻyxatini tuzing", "Гаров пулини беришдан олдин мол-мулк рўйхатини тузинг", "Пеш аз додани гаравпулӣ ҳатман рӯйхати амволро тартиб диҳед", "«Страховой депозит / залог» — garov puli, «опись имущества» — jihozlar roʻyxati.", "«Страховой депозит / залог», «опись имущества».", "«Страховой депозит / залог», «опись имущества»."],
    ["22-dars: Sayohat va Turizm (Rossiya va Markaziy Osiyo)", "22-дарс: Саёҳат ва Туризм", "Дарси 22: Саёҳат ва Сайёҳӣ", "Путешествие по древним городам Самарканду и Бухаре оставило яркие впечатления", "Qadimiy Samarqand va Buxoro shaharlari boʻylab sayohat yorqin taassurot qoldirdi", "Қадимий Самарқанд ва Бухоро бўйлаб саёҳат ёрқин таассурот қолдирди", "Саёҳат дар шаҳрҳои қадимии Самарқанду Бухоро таассуроти дурахшон гузошт", "«По + Dative» (boʻylab): путешествовать по стране, гулять по городу.", "«По + Дательный падеж»: гулять по городу.", "«По + падежи равона»: гулять по городу."],
    ["23-dars: ТРКИ-1 (B1) Imtihon strategiyasi", "23-дарс: ТРКИ-1 (B1) Имтиҳон стратегияси", "Дарси 23: Стратегияи имтиҳони ТРКИ-1 (B1)", "Для получения гражданства или диплома требуется сертификат уровня B1", "Fuqarolik yoki diplom olish uchun B1 darajadagi sertifikat talab qilinadi", "Фуқаролик ёки диплом олиш учун B1 даражадаги сертификат керак", "Барои гирифтани шаҳрвандӣ ё диплом сертификати сатҳи B1 лозим аст", "ТРКИ-1 5 ta qismdan iborat: Leksika/Grammatika, Oʻqish, Tinglash, Yozish va Gapirish.", "ТРКИ-1 5 та қисмдан иборат.", "ТРКИ-1 аз 5 бахш иборат аст."],
    ["24-dars: B1 Yakuniy imtihon: Erkin muloqot", "24-дарс: B1 Якуний имтиҳон", "Дарси 24: Имтиҳони ниҳоии B1", "Я свободно выражаю свои мысли и аргументирую точку зрения по-русски!", "Men rus tilida oʻz fikrlarimni erkin ifoda etaman va nuqtai nazarimni asoslayman!", "Мен рус тилида ўз фикрларимни эркин ифода этаман!", "Ман ба забони русӣ фикрҳои худро озодона баён мекунам!", "Ajoyib! Siz B1 oʻrta darajasini tugatdingiz va B2 bosqichiga oʻtdingiz.", "Ажойиб! Сиз B1 ўрта даражасини тугатдингиз.", "Олӣ! Шумо сатҳи миёнаи B1-ро анҷом додед."]
  ],
  B2: [
    ["5-dars: Feʼllardan yasalgan otlar (Отглагольные существительные)", "5-дарс: Феъллардан ясалган отлар", "Дарси 5: Исмҳои феълӣ", "Подписание договора и согласование бюджета пройдут в пятницу", "Shartnomani imzolash va byudjetni kelishish juma kuni boʻlib oʻtadi", "Шартномани имзолаш ва бюджетни келишиш жума куни бўлиб ўтади", "Имзои шартнома ва мувофиқаи буҷет рӯзи ҷумъа баргузор мешавад", "Rasmiy nutqda «подписать» oʻrniga «подписание + Genitive» (подписание договора) ishlatiladi.", "Расмий нутқда «подписание + Родительный падеж» ишлатилади.", "Дар нутқи расмӣ «подписание + падежи соҳибӣ» истифода мешавад."],
    ["6-dars: Sabab-oqibat konstruksiyalari (Вследствие, ввиду)", "6-дарс: Сабаб-оқибат конструкциялари", "Дарси 6: Сохторҳои сабабу натиҷа", "Ввиду неблагоприятных погодных условий рейс был перенесён", "Noqulay ob-havo sharoiti tufayli reys boshqa vaqtga koʻchirildi", "Ноқулай об-ҳаво шароити туфайли рейс бошқа вақтга кўчирилди", "Бинобар шароити номусоиди обу ҳаво парвоз ба вақти дигар гузаронида шуд", "«Ввиду + Genitive» / «Вследствие + Genitive» — rasmiy sabab koʻrsatkichi.", "«Ввиду + Родительный падеж» — расмий сабаб кўрсаткичи.", "«Ввиду + падежи соҳибӣ» — нишондиҳандаи расмии сабаб."],
    ["7-dars: Maqsad konstruksiyalari (В целях, во избежание)", "7-дарс: Мақсад конструкциялари", "Дарси 7: Сохторҳои мақсад (В целях, во избежание)", "В целях повышения эффективности мы обновили рабочие процессы", "Samaradorlikni oshirish maqsadida biz ish jarayonlarini yangiladik", "Самарадорликни ошириш мақсадида биз иш жараёнларини янгиладик", "Бо мақсади баланд бардоштани самаранокӣ мо равандҳои кориро нав кардем", "«В целях + Genitive» = «...-ish maqsadida».", "«В целях + Родительный падеж» = «...-иш мақсадида».", "«В целях + падежи соҳибӣ» = «бо мақсади...»."],
    ["8-dars: Shart va Istisno (При условии, за исключением)", "8-дарс: Шарт ва Истисно", "Дарси 8: Шарт ва Истисно (За исключением)", "Все пункты согласованы, за исключением сроков поставки", "Yetkazib berish muddatlaridan tashqari barcha bandlar kelishib olindi", "Етказиб бериш муддатларидан ташқари барча бандлар келишилди", "Ҳамаи бандҳо мувофиқа шуданд, ба истиснои мӯҳлатҳои таҳвил", "«За исключением + Genitive» = «...-dan tashqari / ба истиснои...».", "«За исключением + Родительный падеж» = «...-дан ташқари».", "«За исключением + падежи соҳибӣ» = «ба истиснои...»."],
    ["9-dars: Moliya, Investitsiya va Bank leksikasi", "9-дарс: Молия ва Банк лексикаси", "Дарси 9: Луғати молия, сармоягузорӣ ва бонк", "Процентная ставка по кредиту зависит от ключевой ставки банка", "Kredit boʻyicha foiz stavkasi bankning asosiy stavkasiga bogʻliq", "Кредит бўйича фоиз ставкаси банкнинг асосий ставкасига боғлиқ", "Меъёри фоизии қарз ба меъёри асосии бонк вобаста аст", "«Зависеть от чего?» (Genitive): зависеть от курса валют, от условий.", "«Зависеть от чего?»: зависеть от курса валют.", "«Зависеть от чего?»: зависеть от курса валют."],
    ["10-dars: IT, Raqamli texnologiyalar va Sunʼiy intellekt", "10-дарс: IT ва Рақамли технологиялар", "Дарси 10: IT, Технологияҳои рақамӣ ва Зеҳни сунъӣ", "Искусственный интеллект помогает автоматизировать рутинные задачи", "Sunʼiy intellekt kundalik takroriy vazifalarni avtomatlashtirishga yordam beradi", "Сунъий интеллект кундалик вазифаларни автоматлаштиришга ёрдам беради", "Зеҳни сунъӣ барои автоматикунонии вазифаҳои муқаррарӣ кӯмак мекунад", "«Автоматизировать», «внедрять», «оптимизировать» — zamonaviy biznes feʼllari.", "«Автоматизировать», «внедрять», «оптимизировать».", "«Автоматизировать», «внедрять», «оптимизировать»."],
    ["11-dars: Muzokaralarda eʼtirozlarni yumshoq rad etish", "11-дарс: Музокараларда юмшоқ рад этиш", "Дарси 11: Радди нарм дар музокирот", "К сожалению, на данном этапе мы не можем принять это предложение", "Afsuski, hozirgi bosqichda biz ushbu taklifni qabul qila olmaymiz", "Афсуски, ҳозирги босқичда биз ушбу таклифни қабул қила олмаймиз", "Мутаассифона, дар ин марҳила мо ин пешниҳодро қабул карда наметавонем", "«На данном этапе» (hozirgi bosqichda) — biznes etiketida «yoʻq» deyishning madaniyatli yoʻli.", "«На данном этапе» — бизнес этикетида маданиятли рад этиш.", "«На данном этапе» — роҳи боодобонаи рад кардан дар тиҷорат."],
    ["12-dars: Taqqoslash va Tahlil (По сравнению с, в отличие от)", "12-дарс: Таққослаш ва Таҳлил", "Дарси 12: Муқоиса ва Таҳлил (В отличие от)", "В отличие от прошлого квартала, прибыль компании выросла на двадцать процентов", "Oʻtgan chorakdan farqli oʻlaroq, kompaniya foydasi yigirma foizga oʻsdi", "Ўтган чоракдан фарқли ўлароқ, компания фойдаси ўсди", "Бар хилофи семоҳаи гузашта, фоидаи ширкат бист фоиз афзоиш ёфт", "«В отличие от + Genitive» = «...-dan farqli oʻlaroq / бар хилофи...».", "«В отличие от + Родительный падеж».", "«В отличие от + падежи соҳибӣ» = «бар хилофи...»."],
    ["13-dars: Majhul sifatdoshlar (-ЕМЫЙ, -ИМЫЙ, -ННЫЙ)", "13-дарс: Мажҳул сифатдошлар", "Дарси 13: Сифатҳои феълии маҷҳул", "Обсуждаемый на совещании вопрос требует дополнительного анализа", "Yigʻilishda muhokama qilinayotgan masala qoʻshimcha tahlilni talab qiladi", "Йиғилишда муҳокама қилинаётган масала қўшимча таҳлилни талаб қилади", "Масъалае, ки дар ҷаласа муҳокима мешавад, таҳлили иловагиро талаб мекунад", "«Обсуждаемый» (muhokama qilinayotgan), «подписанный» (imzolangan).", "«Обсуждаемый» (муҳокама қилинаётган), «подписанный» (имзоланган).", "«Обсуждаемый» (муҳокимашаванда), «подписанный» (имзошуда)."],
    ["14-dars: Emotsional boylik va Nutq ottenkalari", "14-дарс: Эмоционал бойлик ва Нутқ оттенкалари", "Дарси 14: Рангорангии эҳсосӣ ва Тобишҳои нутқ", "Я искренне восхищаюсь вашим профессионализмом и терпением", "Men sizning professionalligingiz va sabr-toqatingizga chin dildan qoyil qolaman", "Мен сизнинг профессионаллигингизга чин дилдан қойил қоламан", "Ман аз касбият ва сабри шумо самимона ба ваҷд меоям", "«Восхищаться кем? чем?» (Instrumental): восхищаться талантом.", "«Восхищаться талантом, терпением».", "«Восхищаться талантом, терпением»."],
    ["15-dars: Intervyu va Ommaviy nutq (Публичное выступление)", "15-дарс: Оммавий нутқ ва Тақдимот", "Дарси 15: Суханронии оммавӣ ва Муаррифӣ", "Позвольте перейти к следующему слайду нашей презентации", "Taqdimotimizning keyingi slaydiga oʻtishga ruxsat bering", "Тақдимотимизнинг кейинги слайдига ўтишга рухсат беринг", "Иҷозат диҳед ба слайди навбатии муаррифии худ гузарем", "«Позвольте перейти к...» — maʼruza va taqdimotlarda auditoriyani boshqarish iborasi.", "«Позвольте перейти к...» — тақдимот ибораси.", "«Позвольте перейти к...» — ибораи идоракунии шунавандагон."],
    ["16-dars: Jonli suhbat va Zamonaviy shahar slengi", "16-дарс: Замонавий шаҳар сленги", "Дарси 16: Сленги муосири шаҳрӣ ва Муоширати зинда", "Этот проект реально крутой, мы справимся без проблем!", "Bu loyiha haqiqatan ham zoʻr, biz muammosiz uddalaymiz!", "Бу лойиҳа ҳақиқатан ҳам зўр, биз муаммосиз уддалаймиз!", "Ин лоиҳа воқеан олӣ аст, мо бе мушкил аз ӯҳдааш мебароем!", "Jonli nutqda «справиться» (uddasidan chiqish), «разрулить» (hal qilish) kabi soʻzlar uchraydi.", "Жонли нутқда «справиться» (уддасидан чиқиш) кўп учрайди.", "Дар нутқи зинда калимаи «справиться» (аз ӯҳдааш баромадан) бисёр меояд."],
    ["17-dars: Ijtimoiy tarmoqlar va Raqamli etiket", "17-дарс: Ижтимоий тармоқлар ва Этикет", "Дарси 17: Шабакаҳои иҷтимоӣ ва Одоби рақамӣ", "Подписывайтесь на наш канал и делитесь полезными материалами", "Kanalimizga obuna boʻling va foydali materiallar bilan ulashing", "Каналимизга обуна бўлинг ва фойдали материаллар билан улашинг", "Ба канали мо обуна шавед ва маводҳои муфидро мубодила кунед", "«Подписаться на что?» (Accusative): подписаться на канал, на страницу.", "«Подписаться на канал, на страницу».", "«Подписаться на канал, на страницу»."],
    ["18-dars: Ekologiya va Barqaror rivojlanish", "18-дарс: Экология ва Барқарор ривожланиш", "Дарси 18: Экология ва Рушди устувор", "Переход на возобновляемые источники энергии снижает загрязнение среды", "Qayta tiklanuvchi energiya manbalariga oʻtish atrof-muhit ifloslanishini kamaytiradi", "Қайта тикланувчи энергия манбаларига ўтиш ифлосланишни камайтиради", "Гузариш ба манбаъҳои барқароршавандаи энергия ифлосшавии муҳитро коҳиш медиҳад", "«Возобновляемые источники энергии» — qayta tiklanuvchi energiya manbalari.", "«Возобновляемые источники энергии».", "«Возобновляемые источники энергии»."],
    ["19-dars: Huquqiy savodxonlik va Shartnoma bandlari", "19-дарс: Ҳуқуқий саводхонлик", "Дарси 19: Саводнокии ҳуқуқӣ ва Бандҳои шартнома", "Стороны несут ответственность за неисполнение обязательств по договору", "Tomonlar shartnoma boʻyicha majburiyatlarni bajarmaganlik uchun javobgar boʻladilar", "Томонлар шартнома бўйича мажбуриятларни бажармаганлик учун жавобгар", "Тарафҳо барои иҷро накардани ӯҳдадориҳо тибқи шартнома масъулият доранд", "«Нести ответственность за что?» (Accusative): нести ответственность за результат.", "«Нести ответственность за результат».", "«Нести ответственность за результат»."],
    ["20-dars: Psixologiya va Jamoada ishlash", "20-дарс: Психология ва Жамоада ишлаш", "Дарси 20: Равоншиносӣ ва Кор дар гурӯҳ", "Конструктивная обратная связь помогает сотрудникам быстрее расти", "Konstruktiv fikr-mulohaza xodimlarning tezroq oʻsishiga yordam beradi", "Конструктив фикр-мулоҳаза ходимларнинг тезроқ ўсишига ёрдам беради", "Бозخӯрди созанда ба кормандон кӯмак мекунад, ки тезтар рушд кунанд", "«Обратная связь» — qayta aloqa / фикр-мулоҳаза / бозхӯрд.", "«Обратная связь» — қайта алоқа / фикр-мулоҳаза.", "«Обратная связь» — алоқаи баръакс / бозхӯрд."],
    ["21-dars: Kirish soʻzlar va Ishonch darajasi (Безусловно, вероятно)", "21-дарс: Кириш сўзлар ва Ишонч даражаси", "Дарси 21: Калимаҳои туфайлӣ ва Дараҷаи боварӣ", "Безусловно, владение несколькими языками открывает новые горизонты", "Shubhasiz, bir nechta tilni bilish yangi ufqlarni ochadi", "Шубҳасиз, бир нечта тилни билиш янги уфқларни очади", "Бешубҳа, донистани якчанд забон уфуқҳои навро мекушояд", "«Безусловно» (100% ishonch), «вероятно» (ehtimol).", "«Безусловно» (шубҳасиз), «вероятно» (эҳтимол).", "«Безусловно» (бешубҳа), «вероятно» (эҳтимолан)."],
    ["22-dars: Logistika va Xalqaro savdo", "22-дарс: Логистика ва Халқаро савдо", "Дарси 22: Логистика ва Тиҷорати байналмилалӣ", "Таможенное оформление груза заняло всего два рабочих дня", "Yukni bojxona rasmiylashtiruvi atigi ikki ish kunini oldi", "Юкни божхона расмийлаштируви атиги икки иш кунини олди", "Барасмиятдарории гумрукии бор ҳамагӣ ду рӯзи кориро гирифт", "«Таможенное оформление» — bojxona rasmiylashtiruvi / барасмиятдарории гумрукӣ.", "«Таможенное оформление» — божхона расмийлаштируви.", "«Таможенное оформление» — барасмиятдарории гумрукӣ."],
    ["23-dars: ТРКИ-2 (B2) Imtihonga tayyorgarlik", "23-дарс: ТРКИ-2 (B2) Имтиҳонга тайёргарлик", "Дарси 23: Омодагӣ ба имтиҳони ТРКИ-2 (B2)", "Сертификат ТРКИ-2 подтверждает высокий уровень владения русским языком", "ТРКИ-2 sertifikati rus tilini yuqori darajada bilishni tasdiqlaydi", "ТРКИ-2 сертификати рус тилини юқори даражада билишни тасдиқлайди", "Сертификати ТРКИ-2 сатҳи баланди донистани забони русиро тасдиқ мекунад", "B2 darajasi Rossiya universitetlarining magistratura va mutaxassislik yoʻnalishlari uchun yetarli.", "B2 даражаси магистратура учун етарли.", "Сатҳи B2 барои магистратура кифоя аст."],
    ["24-dars: B2 Yakuniy imtihon: Professional rus tili", "24-дарс: B2 Якуний имтиҳон", "Дарси 24: Имтиҳони ниҳоии B2", "Я веду деловые переговоры и читаю профессиональную литературу без словаря!", "Men ishbilarmonlik muzokaralarini olib boraman va kasbiy adabiyotni lugʻatsiz oʻqiyman!", "Мен ишбилармонлик музокараларини олиб бораман!", "Ман музокироти тиҷоратӣ мебарам ва адабиёти касбиро бе луғат мехонам!", "Ajoyib yutuq! Siz B2 darajasini tugatdingiz va eng yuqori C1 bosqichiga chiqdingiz.", "Ажойиб ютуқ! Сиз B2 даражасини тугатдингиз.", "Дастоварди олӣ! Шумо сатҳи B2-ро анҷом додед."]
  ],
  C1: [
    ["5-dars: Ilmiy maqola va Dissertatsiya uslubi", "5-дарс: Илмий мақола ва Диссертация услуби", "Дарси 5: Услуби мақолаи илмӣ ва Диссертатсия", "В рамках данного исследования был проведён сопоставительный анализ языков", "Ushbu tadqiqot doirasida tillarning qiyosiy tahlili oʻtkazildi", "Ушбу тадқиқот доирасида тилларнинг қиёсий таҳлили ўтказилди", "Дар доираи ин тадқиқот таҳлили муқоисавии забонҳо гузаронилди", "«В рамках + Genitive» — ilmiy va rasmiy matnlarning eng koʻp uchraydigan kirish konstruksiyasi.", "«В рамках + Родительный падеж» — илмий конструкция.", "«В рамках + падежи соҳибӣ» — сохтори илмӣ."],
    ["6-dars: Kantselyarizmlar va Rasmiy hujjatlar tili", "6-дарс: Канцеляризмлар ва Расмий ҳужжатлар", "Дарси 6: Ибораҳои расмии идорӣ", "Нижеподписавшиеся стороны пришли к взаимному соглашению по всем вопросам", "Quyida imzo chekkan tomonlar barcha masalalar boʻyicha oʻzaro kelishuvga erishdilar", "Қуйида имзо чеккан томонлар ўзаро келишувга эришдилар", "Тарафҳои дар поён имзогузошта оид ба ҳамаи масъалаҳо ба созиши мутақобила расиданд", "«Прийти к соглашению» (kelishuvga erishmoq), «нижеподписавшиеся» (quyida imzo chekkanlar).", "«Прийти к соглашению», «нижеподписавшиеся».", "«Прийти к соглашению», «нижеподписавшиеся»."],
    ["7-dars: Sinonimik qatorlar va Maʼno nozikliklari", "7-дарс: Синонимик қаторлар", "Дарси 7: Қаторҳои муродифот ва Нозукиҳои маъно", "Этот нюанс играет ключевую роль в понимании всей концепции", "Ushbu nozik jihat butun konsepsiyani tushunishda hal qiluvchi rol oʻynaydi", "Ушбу нозик жиҳат ҳал қилувчи роль ўйнайди", "Ин нозукӣ дар фаҳмидани тамоми консепсия нақши калидӣ мебозад", "«Играть роль» (rol oʻynamoq), «иметь значение» (ahamiyatga ega boʻlmoq) — ikkalasini aralashtirmang!", "«Играть роль» ва «иметь значение» ни аралаштирманг!", "«Играть роль» ва «иметь значение»-ро омехта накунед!"],
    ["8-dars: Feʼl boshqaruvi (Управление глаголов C1)", "8-дарс: Феъл бошқаруви (C1)", "Дарси 8: Идоракунии феълҳо дар сатҳи C1", "Эксперты уделяют особое внимание качеству подготовки специалистов", "Ekspertlar mutaxassislarni tayyorlash sifatiga alohida eʼtibor qaratadilar", "Экспертлар мутахассисларни тайёрлаш сифатига алоҳида эътибор қаратадилар", "Коршиносон ба сифати омодасозии мутахассисон диққати махсус медиҳанд", "«Уделять внимание кому? чему?» (Dative): уделять внимание деталям.", "«Уделять внимание деталям» (Дательный падеж).", "«Уделять внимание деталям» (падежи равона)."],
    ["9-dars: Publitsistik uslub va Analitik sharhlar", "9-дарс: Публицистик услуб", "Дарси 9: Услуби публитсистӣ ва Шарҳҳои таҳлилӣ", "Аналитики отмечают устойчивую тенденцию к цифровизации экономики", "Tahlilchilar iqtisodiyotni raqamlashtirishga boʻlgan barqaror tendensiyani qayd etmoqdalar", "Таҳлилчилар иқтисодиётни рақамлаштириш тенденциясини қайд этмоқдалар", "Таҳлилгарон тамоюли устуворро ба рақамикунонии иқтисодиёт қайд мекунанд", "«Отмечать тенденцию к чему?» (Dative): тенденция к росту.", "«Тенденция к росту» (Дательный падеж).", "«Тенденция к росту» (падежи равона)."],
    ["10-dars: Klassik rus adabiyoti: Pushkin va Chexov", "10-дарс: Классик рус адабиёти", "Дарси 10: Адабиёти классикии рус: Пушкин ва Чехов", "Краткость — сестра таланта, писал Антон Павлович Чехов", "Qisqalik — isteʼdodning singlisidir, deb yozgan edi Anton Pavlovich Chexov", "Қисқалик — истеъдоднинг синглисидир, деб ёзган А.П. Чехов", "Кӯтоҳбаёнӣ — хоҳари истеъдод аст, навишта буд Антон Павлович Чехов", "«Краткость — сестра таланта» — rus adabiyotidagi eng mashhur aforizmlardan biri.", "«Краткость — сестра таланта» — машҳур афоризм.", "«Краткость — сестра таланта» — яке аз ҳикматҳои машҳуртарин."],
    ["11-dars: Falsafiy va Mavhum tushunchalar", "11-дарс: Фалсафий ва Мавҳум тушунчалар", "Дарси 11: Мафҳумҳои фалсафӣ ва абстрактӣ", "Преемственность поколений обеспечивает сохранение культурного наследия", "Avlodlar davomiyligi madaniy merosning saqlanishini taʼminlaydi", "Авлодлар давомийлиги маданий мероснинг сақланишини таъминлайди", "Ворисияти наслҳо ҳифзи мероси фарҳангиро таъмин мекунад", "«Преемственность» (davomiylik / ворисият), «наследие» (meros / мерос).", "«Преемственность» (давомийлик), «наследие» (мерос).", "«Преемственность» (ворисият), «наследие» (мерос)."],
    ["12-dars: Diplomatik til va Xalqaro munosabatlar", "12-дарс: Дипломатик тил", "Дарси 12: Забони дипломатӣ ва Муносибатҳои байналмилалӣ", "Визит делегации прошёл в атмосфере взаимопонимания и конструктивного диалога", "Delegatsiya tashrifi oʻzaro tushunish va konstruktiv muloqot muhitida oʻtdi", "Делегация ташрифи ўзаро тушуниш муҳитида ўтди", "Сафари ҳайат дар фазои ҳамдигарфаҳмӣ ва муколамаи созанда гузашт", "«В атмосфере взаимопонимания» — diplomatik protokolning klassik formulasi.", "«В атмосфере взаимопонимания» — дипломатик формула.", "«В атмосфере взаимопонимания» — ибораи протоколи дипломатӣ."],
    ["13-dars: Murakkab bogʻlovchisiz qoʻshma gaplar", "13-дарс: Боғловчисиз қўшма гаплар", "Дарси 13: Ҷумлаҳои мураккаби бепайвандак", "Успех приходит к тем, кто действует: под лежачий камень вода не течёт", "Muvaffaqiyat harakat qilganlarga keladi: yotgan tosh ostidan suv oqmaydi", "Муваффақият ҳаракат қилганларга келади: ётган тош остидан сув оқмайди", "Муваффақият ба касоне меояд, ки амал мекунанд: зери санги хобида об намедавад", "Ikki nuqta (:) sababni yoki izohni ochib beradi.", "Икки нуқта (:) сабабни ёки изоҳни очиб беради.", "Ду нуқта (:) сабаб ё шарҳро мекушояд."],
    ["14-dars: Metafora, Ironiya va Kinoya (Подтекст)", "14-дарс: Метафора ва Киноя", "Дарси 14: Маҷоз, Киноя ва Маънои пинҳон", "Его слова прозвучали как гром среди ясного неба", "Uning soʻzlari ochiq osmondagi momaqaldiroqdek yangradi", "Унинг сўзлари очиқ осмондаги момақалдироқдек янгради", "Суханони ӯ мисли раъду барқ дар осмони соф садо доданд", "«Как гром среди ясного неба» — mutlaqo kutilmagan voqea.", "«Как гром среди ясного неба» — кутилмаган воқеа.", "«Как гром среди ясного неба» — ҳодисаи тамоман ногаҳонӣ."],
    ["15-dars: Arxaizmlar va Tarixiy leksika", "15-дарс: Архаизмлар ва Тарихий лексика", "Дарси 15: Архаизмҳо ва Луғати таърихӣ", "Великий шёлковый путь веками связывал Восток и Запад", "Buyuk Ipak yoʻli asrlar davomida Sharq va Gʻarbni bogʻlab kelgan", "Буюк Ипак йўли асрлар давомида Шарқ ва Ғарбни боғлаб келган", "Роҳи бузурги Абрешим асрҳо боз Шарқу Ғарбро мепайваст", "«Великий шёлковый путь» — Buyuk Ipak yoʻli / Роҳи бузурги Абрешим.", "«Великий шёлковый путь» — Буюк Ипак йўли.", "«Великий шёлковый путь» — Роҳи бузурги Абрешим."],
    ["16-dars: Notiqlik sanʼati va Ritorik savollar", "16-дарс: Нотиқлик санъати", "Дарси 16: Санъати суханварӣ ва Саволҳои риторикӣ", "Разве можно представить развитие науки без международного обмена опытом?", "Xalqaro tajriba almashinuvisiz ilm-fan rivojini tasavvur qilib boʻladimi?", "Халқаро тажриба алмашинувисиз илм-фан ривожини тасаввур қилиб бўладими?", "Оё рушди илмро бе табодули байналмилалии таҷриба тасаввур кардан мумкин аст?", "«Разве можно...?» — javob talab qilmaydigan kuchli ritorik savol.", "«Разве можно...?» — кучли риторик савол.", "«Разве можно...?» — саволи пурқуввати риторикӣ."],
    ["17-dars: Tilshunoslik va Tarjima nazariyasi", "17-дарс: Тилшунослик ва Таржима назарияси", "Дарси 17: Забоншиносӣ ва Назарияи тарҷума", "Адекватный перевод требует глубокого знания культурных реалий", "Sifatli tarjima madaniy realliklarni chuqur bilishni talab qiladi", "Сифатли таржима маданий реалликларни чуқур билишни талаб қилади", "Тарҷумаи дақиқ дониши амиқи воқеиятҳои фарҳангиро тақозо мекунад", "«Реалии» — muayyan xalq madaniyatiga xos tushunchalar.", "«Реалии» — миллий-маданий тушунчалар.", "«Реалии» — мафҳумҳои хоси фарҳангии халқ."],
    ["18-dars: Yuridik ekspertiza va Arbitraj", "18-дарс: Юридик экспертиза ва Арбитраж", "Дарси 18: Ташхиси ҳуқуқӣ ва Ҳакамӣ", "Все споры и разногласия подлежат урегулированию путём переговоров", "Barcha nizolar va kelishmovchiliklar muzokaralar yoʻli bilan hal qilinishi lozim", "Барча низолар музокаралар йўли билан ҳал қилиниши лозим", "Ҳамаи баҳсу ихтилофҳо бояд тавассути музокирот ҳал карда шаванд", "«Подлежать + Dative» (podleжит рассмотрению — koʻrib chiqilishi lozim).", "«Подлежит рассмотрению / урегулированию».", "«Подлежит рассмотрению / урегулированию»."],
    ["19-dars: Sotsiologiya va Zamonaviy jamiyat", "19-дарс: Социология ва Замонавий жамият", "Дарси 19: Ҷомеашиносӣ ва Ҷомеаи муосир", "Урбанизация и миграция формируют многокультурную среду мегаполисов", "Urbanizatsiya va migratsiya megapolislarning koʻp madaniyatli muhitini shakllantiradi", "Урбанизация мегаполисларнинг кўп маданиятли муҳитини шакллантиради", "Урбанизатсия ва муҳоҷират муҳити бисёрфарҳангии мегаполисҳоро ташаккул медиҳанд", "«Многокультурная среда» — koʻp madaniyatli muhit / муҳити бисёрфарҳангӣ.", "«Многокультурная среда» — кўп маданиятли муҳит.", "«Многокультурная среда» — муҳити бисёрфарҳангӣ."],
    ["20-dars: Esse va Tanqidiy tahlil yozish (Письмо C1)", "20-дарс: Эссе ва Танқидий таҳлил ёзиш", "Дарси 20: Навиштани эссе ва Таҳлили интиқодӣ", "Подводя итог вышесказанному, следует отметить необходимость комплексного подхода", "Yuqorida aytilganlarga yakun yasab, kompleks yondashuv zarurligini taʼkidlash lozim", "Юқорида айтилганларга якун ясаб, комплекс ёндашувни таъкидлаш лозим", "Бо ҷамъбасти гуфтаҳои боло, зарурати равиши маҷмӯиро қайд кардан лозим аст", "«Подводя итог вышесказанному» — esse xulosasi uchun ideal ravishdosh ibora.", "«Подводя итог вышесказанному» — эссе хулосаси.", "«Подводя итог вышесказанному» — ибораи беҳтарин барои хулосаи эссе."],
    ["21-dars: Rus maqollari va Xalq hikmatlari", "21-дарс: Рус мақоллари ва Халқ ҳикматлари", "Дарси 21: Зарбулмасалҳо ва Ҳикматҳои халқии рус", "Век живи — век учись: знания всегда пригодятся в жизни", "Bir asr yasha — bir asr oʻrgan: bilim hayotda har doim asqotadi", "Бир аср яша — бир аср ўрган: билим ҳаётда асқотади", "Як аср зиндагӣ кун — як аср омӯз: дониш ҳамеша дар зиндагӣ ба кор меояд", "«Век живи — век учись» = «Beshikdan qabrgacha ilm izla» / «Аз гаҳвора то гӯр дониш биҷӯй».", "«Век живи — век учись» — илм излаш ҳақида мақол.", "«Век живи — век учись» — зарбулмасал дар бораи илмомӯзӣ."],
    ["22-dars: Kognitiv fan va Xotira mexanizmlari", "22-дарс: Когнитив фан ва Хотира", "Дарси 22: Илми маърифатӣ ва Механизмҳои хотира", "Регулярная практика активирует нейронные связи и закрепляет навык", "Muntazam amaliyot neyron aloqalarni faollashtiradi va koʻnikmani mustahkamlaydi", "Мунтазам амалиёт нейрон алоқаларни фаоллаштиради", "Таҷрибаи мунтазам робитаҳои нейрониро фаъол мекунад ва малакаро мустаҳкам месозад", "«Закреплять навык» — koʻnikmani mustahkamlash / таҳким бахшидани малака.", "«Закреплять навык» — кўникмани мустаҳкамлаш.", "«Закреплять навык» — таҳким бахшидани малака."],
    ["23-dars: ТРКИ-3 (C1) Toʻliq sinov testi", "23-дарс: ТРКИ-3 (C1) Тўлиқ синов тести", "Дарси 23: Санҷиши пурраи ТРКИ-3 (C1)", "Успешная сдача ТРКИ-3 открывает двери в аспирантуру и научную среду", "ТРКИ-3 imtihonini muvaffaqiyatli topshirish aspirantura va ilmiy muhit eshiklarini ochadi", "ТРКИ-3 имтиҳонини топшириш аспирантура эшикларини очади", "Бомуваффақият супоридани ТРКИ-3 дарҳои аспирантура ва муҳити илмиро мекушояд", "C1 darajasi ona tilida soʻzlashuvchiga yaqin erkin va uslubiy jihatdan mukammal nutqni anglatadi.", "C1 даражаси она тилига яқин мукаммал нутқни англатади.", "Сатҳи C1 маънои нутқи озод ва аз ҷиҳати услубӣ мукаммалро дорад."],
    ["24-dars: C1 Bitiruv loyihasi: Rus tili ustasi", "24-дарс: C1 Битирув лойиҳаси: Рус тили устаси", "Дарси 24: Лоиҳаи хатми C1: Устоди забони русӣ", "Я в совершенстве владею русским языком на уровне C1!", "Men rus tilini C1 darajasida mukammal egalladim!", "Мен рус тилини C1 даражасида мукаммал эгалладим!", "Ман забони русиро дар сатҳи C1 ба таври комил аз худ кардам!", "Tabriklaymiz! Siz 0 dan C1 gacha boʻlgan barcha 144 ta darsni muvaffaqiyatli yakunladingiz!", "Табриклаймиз! Сиз 0 дан C1 гача бўлган барча 144 та дарсни якунладингиз!", "Табрик! Шумо ҳамаи 144 дарсро аз 0 то C1 бомуваффақият анҷом додед!"]
  ]
};

const FULL_CURRICULUM_STAGES = CURRICULUM_STAGES.map((stage) => {
  const extras = (EXTRA_LESSONS_BANK[stage.id] || []).map((item, idx) => {
    const [
      tUzLat,
      tUzCyr,
      tTj,
      ruSent,
      trUzLat,
      trUzCyr,
      trTj,
      brUzLat,
      brUzCyr,
      brTj
    ] = item;
    const lessonNum = stage.lessons.length + idx + 1;
    const xpVal = stage.level === 'C1' ? 120 : stage.level.startsWith('B') ? 90 : stage.level === 'A2' ? 70 : 60;
    const words = ruSent.split(/\s+/);
    const shuffled = words
      .map((w, i) => ({ w, order: (i * 5 + 2) % 13 }))
      .sort((a, b) => a.order - b.order)
      .map((x) => x.w);

    return {
      id: `${stage.id.toLowerCase()}-${lessonNum}`,
      xp: xpVal,
      title: { uz_lat: tUzLat, uz_cyr: tUzCyr, tj: tTj },
      grammarBridge: { uz_lat: brUzLat, uz_cyr: brUzCyr, tj: brTj },
      steps: [
        {
          type: 'audio_card',
          prompt: {
            uz_lat: "Jumlani tinglang, oʻqing va talaffuzini mashq qiling:",
            uz_cyr: "Жумлани тингланг, ўқинг ва талаффузини машқ қилинг:",
            tj: "Ҷумларо гӯш кунед, хонед ва талаффузашро машқ кунед:"
          },
          russianText: ruSent,
          tokens: words.map((w) => ({ text: w })),
          translation: { uz_lat: trUzLat, uz_cyr: trUzCyr, tj: trTj }
        },
        {
          type: 'multiple_choice',
          question: {
            uz_lat: `«${ruSent}» gapining toʻgʻri tarjimasini tanlang:`,
            uz_cyr: `«${ruSent}» гапининг тўғри таржимасини танланг:`,
            tj: `Тарҷумаи дурусти ҷумлаи «${ruSent}»-ро интихоб кунед:`
          },
          options: [
            { id: 'a', text: `${trUzLat} / ${trTj}` },
            { id: 'b', text: "Men bugun dam olyapman / Ман имрӯз истироҳат мекунам" },
            { id: 'c', text: "Kechirasiz, bu yerda joy yoʻq / Бубахшед, дар ин ҷо ҷой нест" }
          ],
          correctId: 'a',
          explanation: { uz_lat: brUzLat, uz_cyr: brUzCyr, tj: brTj }
        },
        {
          type: 'sentence_builder',
          question: {
            uz_lat: `Soʻzlardan ushbu gapni tuzing: «${trUzLat}»`,
            uz_cyr: `Сўзлардан ушбу гапни тузинг: «${trUzCyr}»`,
            tj: `Аз калимаҳо ин ҷумларо созед: «${trTj}»`
          },
          words: shuffled,
          correctSentence: ruSent,
          explanation: { uz_lat: trUzLat, uz_cyr: trUzCyr, tj: trTj }
        }
      ]
    };
  });

  return {
    ...stage,
    lessons: [...stage.lessons, ...extras]
  };
});

// ============================================================================
// 4. LINGUISTIC BRIDGE & SHARED WORDS / FALSE FRIENDS DATA
// ============================================================================
const SHARED_WORDS = [
  {
    ru: "Стакан",
    uzLat: "Stakan",
    uzCyr: "Стакан",
    tj: "Истакон / Стакан",
    type: "loanword",
    note: {
      uz_lat: "Bir xil maʼno! Lekin rus tilida koʻplikda «стаканы» boʻladi (-lar qoʻshimchasi oʻrniga).",
      uz_cyr: "Бир хил маъно! Лекин рус тилида кўпликда «стаканы» бўлади.",
      tj: "Маънои якхела! Вале дар русӣ шакли ҷамъ «стаканы» мешавад."
    }
  },
  {
    ru: "Фамилия",
    uzLat: "Familiya (Nasab)",
    uzCyr: "Фамилия",
    tj: "Насаб / Фамилия",
    type: "false_friend",
    note: {
      uz_lat: "Diqqat! Inglizcha «Family» (oila) bilan adashtirmang — rus tilida oila «Семья», «Фамилия» esa faqat nasab!",
      uz_cyr: "Диққат! Инглизча «Family» (оила) билан адаштирманг — рус тилида оила «Семья», «Фамилия» эса фақат насаб!",
      tj: "Диққат! Бо «Family»-и англисӣ (оила) омехта накунед — дар русӣ оила «Семья» аст, «Фамилия» фақат насаб!"
    }
  },
  {
    ru: "Магазин",
    uzLat: "Magazin / Doʻkon",
    uzCyr: "Магазин / Дўкон",
    tj: "Мағоза / Дӯкон",
    type: "loanword",
    note: {
      uz_lat: "Rus tilida erkak jinsi (Мой магазин). «Doʻkonda» deyish uchun «В магазине» (Prepositional) ishlatiladi.",
      uz_cyr: "Рус тилида эркак жинси (Мой магазин). «Дўконда» дейиш учун «В магазине» ишлатилади.",
      tj: "Дар русӣ ҷинси мардона (Мой магазин). Барои «Дар мағоза» гуфтан «В магазине» истифода мешавад."
    }
  },
  {
    ru: "Сарай",
    uzLat: "Omborxona / Molxona",
    uzCyr: "Омборхона / Молхона",
    tj: "Анбор / Оғил",
    type: "false_friend",
    note: {
      uz_lat: "Soxta doʻst! Oʻzbek va tojik tillarida «Saroy» — hashamatli qasr (Дворец), rus tilida esa «Сарай» — yogʻoch omborxona!",
      uz_cyr: "Сохта дўст! Ўзбек ва тожик тилларида «Сарой» — ҳашаматли қаср (Дворец), рус тилида эса «Сарай» — омборхона!",
      tj: "Дӯсти дурӯғин! Дар тоҷикӣ «Сарой» қасри бошукӯҳ (Дворец) аст, аммо дар русӣ «Сарай» анбори чӯбӣ мебошад!"
    }
  },
  {
    ru: "Аптека",
    uzLat: "Dorixona / Apteka",
    uzCyr: "Дорихона / Аптека",
    tj: "Дорухона / Аптека",
    type: "loanword",
    note: {
      uz_lat: "Ayol jinsi (-а bilan tugaydi: Моя аптека). «Dorixonaga» = «В аптеку» (Accusative).",
      uz_cyr: "Аёл жинси (-а билан тугайди: Моя аптека). «Дорихонага» = «В аптеку».",
      tj: "Ҷинси занона (бо -а тамом мешавад: Моя аптека). «Ба дорухона» = «В аптеку»."
    }
  },
  {
    ru: "Урод",
    uzLat: "Xunuk / Badbashara",
    uzCyr: "Хунук / Бадбашара",
    tj: "Безеб / Бадсурат",
    type: "false_friend",
    note: {
      uz_lat: "Ehtiyot boʻling! «Урод» rus tilida juda qoʻpol haqorat soʻzi (xunuk/maxluq), hech qachon hazillashib ishlatmang.",
      uz_cyr: "Эҳтиёт бўлинг! «Урод» рус тилида жуда қўпол ҳақорат сўзи, ҳеч қачон ҳазиллашиб ишлатманг.",
      tj: "Эҳтиёт бошед! «Урод» дар забони русӣ калимаи бисёр дағал ва таҳқиромез аст."
    }
  }
];

// ============================================================================
// 5. AI TUTOR SCENARIOS & SMART FALLBACK ENGINE
// ============================================================================
const TUTOR_SCENARIOS = [
  {
    id: 'job',
    icon: Briefcase,
    title: {
      uz_lat: "Ish suhbati (Moskva)",
      uz_cyr: "Иш суҳбати (Москва)",
      tj: "Мусоҳибаи корӣ (Маскав)"
    },
    initialAi: {
      russian: "Здравствуйте! Проходите, присаживайтесь. Расскажите немного о себе и вашем опыте работы.",
      tokens: [
        { text: "Здравствуйте! Проходите, присаживайтесь. Расскажите немного" },
        { text: "о себе", case: "pre" },
        { text: "и" },
        { text: "вашем опыте", case: "pre" },
        { text: "работы.", case: "gen" }
      ],
      translation: {
        uz_lat: "Assalomu alaykum! Kiring, oʻtiring. Oʻzingiz va ish tajribangiz haqida qisqacha gapirib bering.",
        uz_cyr: "Ассалому алайкум! Киринг, ўтиринг. Ўзингиз ва иш тажрибангиз ҳақида қисқача гапириб беринг.",
        tj: "Ассалому алайкум! Дароед, шинед. Дар бораи худ ва таҷрибаи кориатон каме нақл кунед."
      }
    }
  },
  {
    id: 'rent',
    icon: ShieldCheck,
    title: {
      uz_lat: "Kvartira ijarasi",
      uz_cyr: "Квартира ижараси",
      tj: "Иҷораи хона (квартира)"
    },
    initialAi: {
      russian: "Добрый день! Вы звонили по объявлению насчёт однокомнатной квартиры у метро?",
      tokens: [
        { text: "Добрый день!", case: "acc" },
        { text: "Вы звонили" },
        { text: "по объявлению", case: "dat" },
        { text: "насчёт" },
        { text: "однокомнатной квартиры", case: "gen" },
        { text: "у метро?", case: "gen" }
      ],
      translation: {
        uz_lat: "Xayrli kun! Metro yonidagi bir xonali kvartira eʼloni boʻyicha qoʻngʻiroq qilganmidingiz?",
        uz_cyr: "Хайрли кун! Метро ёнидаги бир хонали квартира эълони бўйича қўнғироқ қилганмидингиз?",
        tj: "Рӯз ба хайр! Шумо аз рӯи эълон оид ба хонаи якҳуҷрагӣ дар назди метро занг задед?"
      }
    }
  },
  {
    id: 'doctor',
    icon: GraduationCap,
    title: {
      uz_lat: "Shifokor qabulida",
      uz_cyr: "Шифокор қабулида",
      tj: "Дар қабули духтур"
    },
    initialAi: {
      russian: "Здравствуйте! На что жалуетесь? Что у вас болит и как давно?",
      tokens: [
        { text: "Здравствуйте! На что жалуетесь? Что у" },
        { text: "вас", case: "gen" },
        { text: "болит и как давно?" }
      ],
      translation: {
        uz_lat: "Assalomu alaykum! Nimadan shikoyatingiz bor? Qayeringiz ogʻriyapti va qachondan beri?",
        uz_cyr: "Ассалому алайкум! Нимадан шикоятингиз бор? Қаерингиз оғрияпти ва қачондан бери?",
        tj: "Ассалому алайкум! Аз чӣ шикоят доред? Куҷоятон дард мекунад ва аз кай боз?"
      }
    }
  }
];

// ============================================================================
// MAIN APPLICATION COMPONENT
// ============================================================================
export default function App() {
  // User Profile & First-Visit Onboarding State (Name + Goal + Level only)
  const [currentUser, setCurrentUser] = useState(() => {
    if (typeof window === 'undefined') return null;
    try {
      const savedUser = safeStorage.get('ustozrus_active_user');
      return savedUser ? JSON.parse(savedUser) : null;
    } catch {
      return null;
    }
  });

  const [authName, setAuthName] = useState('');
  const [authGoal, setAuthGoal] = useState('work');
  const [authStartLevel, setAuthStartLevel] = useState('A0');
  const [authError, setAuthError] = useState('');
  const [showProfileModal, setShowProfileModal] = useState(false);

  // User Preferences & Gamification State
  const [lang, setLang] = useState(() => currentUser?.preferredLang || 'uz_lat'); // 'uz_lat' | 'uz_cyr' | 'tj'
  const [activeTab, setActiveTab] = useState('roadmap'); // 'roadmap' | 'tutor' | 'bridge'
  const [showCases, setShowCases] = useState(true);
  const [xp, setXp] = useState(() => currentUser?.xp ?? 50);
  const [streak, setStreak] = useState(() => currentUser?.streak ?? 1);
  const [completedLessons, setCompletedLessons] = useState(() => currentUser?.completedLessons ?? []);
  const [selectedLevelFilter, setSelectedLevelFilter] = useState('ALL');
  const [customLessonsByStage, setCustomLessonsByStage] = useState(() => {
    if (typeof window === 'undefined') return {};
    try {
      const saved = safeStorage.get('ustozrus_custom_lessons');
      return saved ? JSON.parse(saved) : {};
    } catch {
      return {};
    }
  });
  const [generatingStageId, setGeneratingStageId] = useState(null);
  const [pendingStageForAiLesson, setPendingStageForAiLesson] = useState(null);
  const [roadmapError, setRoadmapError] = useState('');
  const [activeLesson, setActiveLesson] = useState(null);
  const [stepIndex, setStepIndex] = useState(0);
  const [selectedOption, setSelectedOption] = useState(null);
  const [builtWords, setBuiltWords] = useState([]);
  const [blankInput, setBlankInput] = useState('');
  const [stepStatus, setStepStatus] = useState('idle'); // 'idle' | 'correct' | 'incorrect'
  const [lessonFinished, setLessonFinished] = useState(false);

  // AI Tutor State
  const [selectedScenario, setSelectedScenario] = useState(TUTOR_SCENARIOS[0]);
  const [chatHistory, setChatHistory] = useState([]);
  const [userMessage, setUserMessage] = useState('');
  const [isAiLoading, setIsAiLoading] = useState(false);
  const [loadingSeconds, setLoadingSeconds] = useState(0);
  const abortControllerRef = useRef(null);

  // Persistent Gemini API Key (loads from localStorage/sessionStorage safely)
  const [apiKey, setApiKey] = useState(() =>
    typeof window !== 'undefined' ? safeStorage.get('ustozrus_gemini_api_key') : ''
  );
  const [inlineKeyInput, setInlineKeyInput] = useState('');
  const [showKeyModal, setShowKeyModal] = useState(false);
  const [tempApiKey, setTempApiKey] = useState('');
  const [visibleTranslations, setVisibleTranslations] = useState({});
  const [isListeningMic, setIsListeningMic] = useState(false);

  // Natural Russian Voice & Gemini TTS Settings State
  const [ruVoices, setRuVoices] = useState([]);
  const [selectedVoiceURI, setSelectedVoiceURI] = useState(() =>
    typeof window !== 'undefined' ? safeStorage.get('ustozrus_voice_uri') : ''
  );
  const [useGeminiTts, setUseGeminiTts] = useState(() =>
    typeof window !== 'undefined' ? safeStorage.get('ustozrus_use_gemini_tts') === 'true' : false
  );
  const [geminiVoiceName, setGeminiVoiceName] = useState('Kore');
  const [showVoiceModal, setShowVoiceModal] = useState(false);
  const [isSpeakingAudio, setIsSpeakingAudio] = useState(false);
  const activeAudioRef = useRef(null);

  // Footer contact copy & quick message state
  const [copiedContact, setCopiedContact] = useState('');
  const [supportMessage, setSupportMessage] = useState('');
  const [supportSentNotice, setSupportSentNotice] = useState(false);

  const handleCopyContact = (value, key) => {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(value).then(() => {
          setCopiedContact(key);
          setTimeout(() => setCopiedContact(''), 2000);
        }).catch(() => {
          fallbackCopyText(value, key);
        });
      } else {
        fallbackCopyText(value, key);
      }
    } catch {
      fallbackCopyText(value, key);
    }
  };

  const fallbackCopyText = (value, key) => {
    try {
      const textArea = document.createElement("textarea");
      textArea.value = value;
      textArea.style.position = "fixed";  // Avoid scrolling to bottom
      textArea.style.opacity = "0";
      document.body.appendChild(textArea);
      textArea.focus();
      textArea.select();
      const successful = document.execCommand('copy');
      document.body.removeChild(textArea);
      if (successful) {
        setCopiedContact(key);
        setTimeout(() => setCopiedContact(''), 2000);
      }
    } catch {}
  };

  const handleSendSupportNote = (e) => {
    e.preventDefault();
    const text = supportMessage.trim();
    if (!text) return;
    setSupportSentNotice(true);
    setSupportMessage('');
    try {
      const subject = encodeURIComponent(`UstozRus — Обращение от ${currentUser?.name || 'пользователя'}`);
      const body = encodeURIComponent(text);
      window.open(`mailto:shavkatbek0905@gmail.com?subject=${subject}&body=${body}`, '_blank');
    } catch {}
    setTimeout(() => setSupportSentNotice(false), 4000);
  };

  const chatEndRef = useRef(null);
  const t = I18N[lang];

  // Persist current user's progress (XP, streak, completed lessons, language) automatically
  useEffect(() => {
    if (!currentUser) return;
    const updatedUser = {
      ...currentUser,
      preferredLang: lang,
      xp,
      streak,
      completedLessons
    };
    safeStorage.set('ustozrus_active_user', JSON.stringify(updatedUser));
  }, [xp, streak, completedLessons, lang]);

  // Quick Profile Creation Handler (No phone, email, or password required)
  const handleCreateProfileSubmit = (e) => {
    e.preventDefault();
    setAuthError('');
    const cleanName = authName.trim();

    if (!cleanName) {
      setAuthError(t.auth.errNameRequired);
      return;
    }

    const newProfile = {
      id: `user-${Date.now()}`,
      name: cleanName,
      goal: authGoal,
      startLevel: authStartLevel,
      preferredLang: lang,
      xp: 50,
      streak: 1,
      completedLessons: [],
      createdAt: new Date().toISOString()
    };

    safeStorage.set('ustozrus_active_user', JSON.stringify(newProfile));
    setCurrentUser(newProfile);
    setXp(50);
    setStreak(1);
    setCompletedLessons([]);
    setSelectedLevelFilter(authStartLevel === 'A0' ? 'ALL' : authStartLevel);
    setAuthName('');
  };

  const handleLogout = () => {
    safeStorage.remove('ustozrus_active_user');
    setCurrentUser(null);
    setActiveLesson(null);
    setShowProfileModal(false);
  };

  // Load and rank natural Russian system voices asynchronously
  useEffect(() => {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;

    const loadVoices = () => {
      const allVoices = window.speechSynthesis.getVoices();
      const filtered = allVoices.filter(
        (v) =>
          v.lang.toLowerCase().startsWith('ru') ||
          v.name.toLowerCase().includes('russian') ||
          v.name.toLowerCase().includes('русский')
      );

      // Rank natural / neural voices first
      const scoreVoice = (v) => {
        const name = v.name.toLowerCase();
        if (name.includes('natural')) return 100;
        if (name.includes('google')) return 90;
        if (name.includes('svetlana') || name.includes('dmitry')) return 85;
        if (name.includes('milena') || name.includes('yuri') || name.includes('irina')) return 80;
        return 10;
      };

      const sorted = [...filtered].sort((a, b) => scoreVoice(b) - scoreVoice(a));
      setRuVoices(sorted);

      if (sorted.length > 0 && !safeStorage.get('ustozrus_voice_uri')) {
        setSelectedVoiceURI(sorted[0].voiceURI);
      }
    };

    loadVoices();
    window.speechSynthesis.onvoiceschanged = loadVoices;
    return () => {
      window.speechSynthesis.onvoiceschanged = null;
    };
  }, []);

  // Initialize chat when scenario changes
  useEffect(() => {
    setChatHistory([
      {
        id: 'init-1',
        role: 'ai',
        russian: selectedScenario.initialAi.russian,
        tokens: selectedScenario.initialAi.tokens,
        translation: selectedScenario.initialAi.translation[lang]
      }
    ]);
    setVisibleTranslations({});
  }, [selectedScenario, lang]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [chatHistory]);

  useEffect(() => {
    if (!isAiLoading) {
      setLoadingSeconds(0);
      return;
    }
    const timer = setInterval(() => {
      setLoadingSeconds((prev) => prev + 1);
    }, 1000);
    return () => clearInterval(timer);
  }, [isAiLoading]);

  // Text-to-Speech (Supports Gemini Studio Natural Audio + Clean Browser TTS)
  const speakRussian = async (rawText, rate = 0.95) => {
    const cleanText = cleanRussianForSpeech(rawText);
    if (!cleanText || typeof window === 'undefined') return;

    // Stop any currently playing audio
    if (activeAudioRef.current) {
      activeAudioRef.current.pause();
      activeAudioRef.current = null;
    }
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }

    // 1. If Gemini Studio TTS is enabled (or API key is present & toggled on)
    if (useGeminiTts) {
      try {
        setIsSpeakingAudio(true);
        const speedInstruction =
          rate < 0.8
            ? 'Произнеси медленно, чётко и разборчиво для ученика: '
            : 'Произнеси естественно и дружелюбно на чистом русском языке: ';

        const apiUrl = `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-tts:generateContent?key=${apiKey}`;
        const response = await fetch(apiUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            contents: [{ parts: [{ text: `${speedInstruction}${cleanText}` }] }],
            generationConfig: {
              responseModalities: ['AUDIO'],
              speechConfig: {
                voiceConfig: {
                  prebuiltVoiceConfig: { voiceName: geminiVoiceName }
                }
              }
            }
          })
        });

        if (response.ok) {
          const result = await response.json();
          const part = result?.candidates?.[0]?.content?.parts?.[0];
          const audioData = part?.inlineData?.data;
          const mimeType = part?.inlineData?.mimeType || 'audio/L16;rate=24000';

          if (audioData) {
            const rateMatch = mimeType.match(/rate=(\d+)/);
            const sampleRate = rateMatch ? parseInt(rateMatch[1], 10) : 24000;
            const pcmBuffer = base64ToArrayBuffer(audioData);
            const pcm16 = new Int16Array(pcmBuffer);
            const wavBlob = pcmToWav(pcm16, sampleRate);
            const audioUrl = URL.createObjectURL(wavBlob);

            const audio = new Audio(audioUrl);
            activeAudioRef.current = audio;
            audio.onended = () => {
              setIsSpeakingAudio(false);
              URL.revokeObjectURL(audioUrl);
            };
            audio.onerror = () => setIsSpeakingAudio(false);
            await audio.play();
            return;
          }
        }
      } catch (err) {
        // Fallback smoothly to browser TTS if network/quota fails
      } finally {
        setIsSpeakingAudio(false);
      }
    }

    // 2. Clean Browser Web Speech API TTS Fallback
    if ('speechSynthesis' in window) {
      const utterance = new SpeechSynthesisUtterance(cleanText);
      utterance.lang = 'ru-RU';
      utterance.rate = rate;
      utterance.pitch = 1.0;

      const chosenVoice =
        ruVoices.find((v) => v.voiceURI === selectedVoiceURI) || ruVoices[0];
      if (chosenVoice) {
        utterance.voice = chosenVoice;
      }

      utterance.onstart = () => setIsSpeakingAudio(true);
      utterance.onend = () => setIsSpeakingAudio(false);
      utterance.onerror = () => setIsSpeakingAudio(false);
      window.speechSynthesis.speak(utterance);
    }
  };

  // Speech-to-Text Microphone Input (ru-RU)
  const startVoiceInput = () => {
    if (typeof window === 'undefined') return;
    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) return;

    const recognition = new SpeechRecognition();
    recognition.lang = 'ru-RU';
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => setIsListeningMic(true);
    recognition.onresult = (event) => {
      const transcript = event.results?.[0]?.[0]?.transcript || '';
      if (transcript) {
        setUserMessage((prev) => (prev ? `${prev} ${transcript}` : transcript));
      }
    };
    recognition.onerror = () => setIsListeningMic(false);
    recognition.onend = () => setIsListeningMic(false);
    recognition.start();
  };

  // Interactive Lesson Player Controls
  const openLesson = (lesson) => {
    setActiveLesson(lesson);
    setStepIndex(0);
    setSelectedOption(null);
    setBuiltWords([]);
    setBlankInput('');
    setStepStatus('idle');
    setLessonFinished(false);
  };

  const handleNextStep = () => {
    if (!activeLesson) return;
    if (stepIndex + 1 < activeLesson.steps.length) {
      setStepIndex((prev) => prev + 1);
      setSelectedOption(null);
      setBuiltWords([]);
      setBlankInput('');
      setStepStatus('idle');
    } else {
      setLessonFinished(true);
      if (!completedLessons.includes(activeLesson.id)) {
        setCompletedLessons((prev) => [...prev, activeLesson.id]);
        setXp((prev) => prev + (activeLesson.xp || 50));
      }
    }
  };

  const handleCheckStep = () => {
    if (!activeLesson) return;
    const step = activeLesson.steps[stepIndex];
    if (!step) return;

    if (step.type === 'audio_card') {
      handleNextStep();
      return;
    }

    if (step.type === 'multiple_choice') {
      if (!selectedOption) return;
      setStepStatus(selectedOption === step.correctId ? 'correct' : 'incorrect');
      return;
    }

    if (step.type === 'sentence_builder') {
      if (builtWords.length === 0) return;
      const assembled = builtWords.join(' ').replace(/\s+/g, ' ').trim();
      const expected = step.correctSentence.replace(/\s+/g, ' ').trim();
      setStepStatus(assembled === expected ? 'correct' : 'incorrect');
      return;
    }

    if (step.type === 'fill_blank') {
      if (!blankInput.trim()) return;
      const isMatch =
        blankInput.trim().toLowerCase() === step.correctAnswer.trim().toLowerCase();
      setStepStatus(isMatch ? 'correct' : 'incorrect');
    }
  };

  // Dynamic AI Lesson Generator for any stage (A0 -> C1)
  const handleGenerateExtraLesson = async (stage, overrideKey = '') => {
    if (generatingStageId) return;
    setRoadmapError('');

    const effectiveKey = (
      overrideKey ||
      apiKey ||
      safeStorage.get('ustozrus_gemini_api_key') ||
      ''
    ).trim();

    // Require Gemini API key first and remember which stage the user clicked
    if (!effectiveKey) {
      setPendingStageForAiLesson(stage);
      setTempApiKey('');
      setShowKeyModal(true);
      return;
    }

    setGeneratingStageId(stage.id);
    const existingLessons = [
      ...stage.lessons,
      ...(customLessonsByStage[stage.id] || [])
    ];
    const nextNum = existingLessons.length + 1;
    const existingTopics = existingLessons.map((l) => l.title.uz_lat).join('; ');

    try {
      const prompt = `Create 1 brand-new, authentic Russian language lesson for CEFR level ${stage.level} (${stage.title.uz_lat}) tailored for native speakers of Uzbek (Latin & Cyrillic) and Tajik (Cyrillic).
Lesson number: ${nextNum}. Avoid repeating these existing topics: [${existingTopics}].
Return strict JSON matching this schema:
{
  "titleUzLat": "string (e.g. '${nextNum}-dars: ...')",
  "titleUzCyr": "string",
  "titleTj": "string",
  "bridgeUzLat": "string (clear grammar comparison between Russian and Uzbek)",
  "bridgeUzCyr": "string",
  "bridgeTj": "string (clear grammar comparison between Russian and Tajik)",
  "russianSentence": "string (practical Russian sentence for level ${stage.level})",
  "transUzLat": "string",
  "transUzCyr": "string",
  "transTj": "string",
  "quizQuestionUzLat": "string",
  "quizQuestionUzCyr": "string",
  "quizQuestionTj": "string",
  "optionA": "string",
  "optionB": "string",
  "optionC": "string",
  "correctId": "a",
  "explanationUzLat": "string",
  "explanationUzCyr": "string",
  "explanationTj": "string",
  "builderPromptUzLat": "string",
  "builderPromptUzCyr": "string",
  "builderPromptTj": "string",
  "builderSentence": "string (3-5 Russian words sentence)"
}`;
      const url = `https://generativelanguage.googleapis.com/v1beta/models/gemini-3-flash-preview:generateContent?key=${encodeURIComponent(effectiveKey)}`;
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 18000);
      let data;
      try {
        data = await fetchGeminiWithModelFallback({
          effectiveKey,
          signal: controller.signal,
          bodyPayload: {
            contents: [{ parts: [{ text: prompt }] }],
            generationConfig: {
              temperature: 0.6,
              maxOutputTokens: 1500,
              thinkingConfig: { thinkingBudget: 0 },
              responseMimeType: 'application/json',
              responseSchema: {
                type: 'OBJECT',
                properties: {
                  titleUzLat: { type: 'STRING' },
                  titleUzCyr: { type: 'STRING' },
                  titleTj: { type: 'STRING' },
                  bridgeUzLat: { type: 'STRING' },
                  bridgeUzCyr: { type: 'STRING' },
                  bridgeTj: { type: 'STRING' },
                  russianSentence: { type: 'STRING' },
                  transUzLat: { type: 'STRING' },
                  transUzCyr: { type: 'STRING' },
                  transTj: { type: 'STRING' },
                  quizQuestionUzLat: { type: 'STRING' },
                  quizQuestionUzCyr: { type: 'STRING' },
                  quizQuestionTj: { type: 'STRING' },
                  optionA: { type: 'STRING' },
                  optionB: { type: 'STRING' },
                  optionC: { type: 'STRING' },
                  correctId: { type: 'STRING' },
                  explanationUzLat: { type: 'STRING' },
                  explanationUzCyr: { type: 'STRING' },
                  explanationTj: { type: 'STRING' },
                  builderPromptUzLat: { type: 'STRING' },
                  builderPromptUzCyr: { type: 'STRING' },
                  builderPromptTj: { type: 'STRING' },
                  builderSentence: { type: 'STRING' }
                },
                required: [
                  'titleUzLat',
                  'titleUzCyr',
                  'titleTj',
                  'bridgeUzLat',
                  'bridgeUzCyr',
                  'bridgeTj',
                  'russianSentence',
                  'transUzLat',
                  'transUzCyr',
                  'transTj',
                  'quizQuestionUzLat',
                  'quizQuestionUzCyr',
                  'quizQuestionTj',
                  'optionA',
                  'optionB',
                  'optionC',
                  'correctId',
                  'builderSentence'
                ]
              }
            }
          }
        });
      } finally {
        clearTimeout(timeoutId);
      }

      const raw = extractGeminiReplyText(data);
      if (!raw) {
        throw new Error('Пустой ответ от Gemini API.');
      }

      const parsed = extractJsonObject(raw);
      if (!parsed) {
        throw new Error('Не удалось распознать структуру урока от Gemini API. Попробуйте ещё раз.');
      }
      const builderClean = (
        parsed.builderSentence ||
        parsed.russianSentence ||
        'Я изучаю русский язык.'
      ).trim();
      const shuffledWords = builderClean
        .split(/\s+/)
        .map((w, idx) => ({ w, sort: (idx * 7 + 3) % 11 }))
        .sort((a, b) => a.sort - b.sort)
        .map((item) => item.w);

      const generatedLesson = {
        id: `${stage.id.toLowerCase()}-ai-${Date.now()}`,
        xp: stage.level === 'C1' ? 120 : stage.level.startsWith('B') ? 90 : 70,
        title: {
          uz_lat: parsed.titleUzLat || `${nextNum}-dars (${stage.level})`,
          uz_cyr: parsed.titleUzCyr || `${nextNum}-дарс (${stage.level})`,
          tj: parsed.titleTj || `Дарси ${nextNum} (${stage.level})`
        },
        grammarBridge: {
          uz_lat: parsed.bridgeUzLat || stage.desc.uz_lat,
          uz_cyr: parsed.bridgeUzCyr || stage.desc.uz_cyr,
          tj: parsed.bridgeTj || stage.desc.tj
        },
        steps: [
          {
            type: 'audio_card',
            prompt: {
              uz_lat: "Yangi jumlani tinglang va talaffuz qiling:",
              uz_cyr: "Янги жумлани тингланг ва талаффуз қилинг:",
              tj: "Ҷумлаи навро гӯш кунед ва талаффуз намоед:"
            },
            russianText: parsed.russianSentence || "Практика — лучший путь к успеху.",
            tokens: (parsed.russianSentence || "Практика — лучший путь к успеху.")
              .split(' ')
              .map((w) => ({ text: w })),
            translation: {
              uz_lat: parsed.transUzLat || "",
              uz_cyr: parsed.transUzCyr || "",
              tj: parsed.transTj || ""
            }
          },
          {
            type: 'multiple_choice',
            question: {
              uz_lat: parsed.quizQuestionUzLat || "Toʻgʻri javobni tanlang:",
              uz_cyr: "Тўғри жавобни танланг:",
              tj: "Ҷавоби дурустро интихоб кунед:"
            },
            options: [
              { id: 'a', text: parsed.optionA || "Вариант A" },
              { id: 'b', text: parsed.optionB || "Вариант B" },
              { id: 'c', text: parsed.optionC || "Вариант C" }
            ],
            correctId: ['a', 'b', 'c'].includes(parsed.correctId) ? parsed.correctId : 'a',
            explanation: {
              uz_lat: parsed.explanationUzLat || "",
              uz_cyr: parsed.explanationUzCyr || "",
              tj: parsed.explanationTj || ""
            }
          },
          {
            type: 'sentence_builder',
            question: {
              uz_lat: parsed.builderPromptUzLat || "Soʻzlardan toʻgʻri ruscha gap tuzing:",
              uz_cyr: parsed.builderPromptUzCyr || "Сўзлардан тўғри русча гап тузинг:",
              tj: parsed.builderPromptTj || "Аз калимаҳо ҷумлаи дурусти русӣ созед:"
            },
            words: shuffledWords,
            correctSentence: builderClean,
            explanation: {
              uz_lat: parsed.transUzLat || builderClean,
              uz_cyr: parsed.transUzCyr || builderClean,
              tj: parsed.transTj || builderClean
            }
          }
        ]
      };

      setCustomLessonsByStage((prev) => {
        const updated = {
          ...prev,
          [stage.id]: [...(prev[stage.id] || []), generatedLesson]
        };
        safeStorage.set('ustozrus_custom_lessons', JSON.stringify(updated));
        return updated;
      });
      // Immediately open the newly generated lesson so the user doesn't wait
      openLesson(generatedLesson);
    } catch (err) {
      const isAbort = err?.name === 'AbortError';
      setRoadmapError(
        isAbort
          ? 'Превышено время ожидания (12 сек). Попробуйте ещё раз или выберите любой из 24 готовых уроков ниже.'
          : err?.message || 'Gemini API bilan bogʻlanishda xatolik yuz berdi.'
      );
    } finally {
      setGeneratingStageId(null);
    }
  };

  // Gemini AI Tutor Message Handler (Multi-turn context + Explicit Error Reporting)
  const handleSendMessage = async (e) => {
    e?.preventDefault();
    const trimmed = userMessage.trim();
    if (!trimmed || isAiLoading) return;

    const userMsgObj = {
      id: Date.now().toString(),
      role: 'user',
      text: trimmed
    };
    const updatedHistory = [...chatHistory, userMsgObj];
    setChatHistory(updatedHistory);
    setUserMessage('');
    setIsAiLoading(true);

    const targetLangDesc =
      lang === 'tj'
        ? 'Tajik (Забони тоҷикӣ in Cyrillic)'
        : lang === 'uz_cyr'
        ? 'Uzbek (Ўзбек тили in Cyrillic)'
        : 'Uzbek (Oʻzbek tili in Latin)';

    const effectiveKey = (apiKey || safeStorage.get('ustozrus_gemini_api_key') || '').trim();

    // If no API key is provided, run an intelligent context-aware Demo Mode
    if (!effectiveKey) {
      await new Promise((r) => setTimeout(r, 350));
      const localReply = buildLocalTutorReply(trimmed, lang, '');
      setChatHistory((prev) => [
        ...prev,
        {
          id: (Date.now() + 1).toString(),
          role: 'ai',
          russian: localReply.russianReply,
          translation: localReply.translation,
          hasMistakes: localReply.hasMistakes,
          correctionExplanation: localReply.correctionExplanation
        }
      ]);
      setIsAiLoading(false);
      return;
    }

    // LIVE GEMINI API CALL WITH MULTI-MODEL FALLBACK & FULL CONVERSATION HISTORY
    try {
      const systemPrompt = `You are "Ustoz AI", a fast, friendly Russian tutor for native speakers of ${targetLangDesc}.
Scenario: ${selectedScenario.title.uz_lat}.
Respond ONLY with valid JSON:
{"russianReply":"1-2 short natural sentences in Russian","translation":"translation in ${targetLangDesc}","hasMistakes":false,"correctionExplanation":"brief grammar tip or praise in ${targetLangDesc}"}
Rules:
1. Reply concisely in Russian continuing the roleplay.
2. If input is gibberish/unclear (e.g. "вар"), politely ask to clarify in Russian and guide them in ${targetLangDesc}.
3. If there are Russian grammar/gender/case errors or non-Russian script, set "hasMistakes": true and explain briefly in ${targetLangDesc}.`;

      const contents = updatedHistory
        .filter((m) => !m.isError)
        .slice(-4)
        .map((m) => ({
          role: m.role === 'ai' ? 'model' : 'user',
          parts: [{ text: m.role === 'ai' ? m.russian : m.text }]
        }));

      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }
      const controller = new AbortController();
      abortControllerRef.current = controller;
      const timeoutId = setTimeout(() => controller.abort(), 35000);

      let data;
      try {
        data = await fetchGeminiWithModelFallback({
          effectiveKey,
          signal: controller.signal,
          bodyPayload: {
            contents,
            systemInstruction: { parts: [{ text: systemPrompt }] },
            generationConfig: {
              temperature: 0.6,
              maxOutputTokens: 2048,
              responseMimeType: 'application/json'
            }
          }
        });
      } finally {
        clearTimeout(timeoutId);
      }

      const rawText = extractGeminiReplyText(data);
      if (!rawText) {
        throw new Error('Пустой ответ от модели Gemini (проверьте фильтры или квоту).');
      }

      const parsed = extractJsonObject(rawText) || {
        russianReply: rawText.replace(/```json|```/gi, '').trim(),
        translation: '',
        hasMistakes: false,
        correctionExplanation: ''
      };

      setChatHistory((prev) => [
        ...prev,
        {
          id: (Date.now() + 1).toString(),
          role: 'ai',
          russian: parsed.russianReply,
          translation: parsed.translation,
          hasMistakes: Boolean(parsed.hasMistakes),
          correctionExplanation: parsed.correctionExplanation
        }
      ]);
      setXp((prev) => prev + 10);
    } catch (err) {
      if (err?.code === 'QUOTA_EXCEEDED' || err?.code === 'SERVICE_UNAVAILABLE') {
        const localReply = buildLocalTutorReply(trimmed, lang, err.code);
        setChatHistory((prev) => [
          ...prev,
          {
            id: (Date.now() + 1).toString(),
            role: 'ai',
            russian: localReply.russianReply,
            translation: localReply.translation,
            hasMistakes: localReply.hasMistakes,
            correctionExplanation: localReply.correctionExplanation
          }
        ]);
      } else {
        const isTimeoutOrAbort = err?.name === 'AbortError';
        setChatHistory((prev) => [
          ...prev,
          {
            id: (Date.now() + 1).toString(),
            role: 'ai',
            isError: true,
            failedUserText: trimmed,
            errorMessage: isTimeoutOrAbort
              ? 'Превышено время ожидания ответа (35 сек). Нажмите «Повторить» или проверьте соединение.'
              : err?.message || 'Ошибка соединения с Gemini API'
          }
        ]);
      }
    } finally {
      abortControllerRef.current = null;
      setIsAiLoading(false);
    }
  };

  // ==========================================================================
  // FIRST-VISIT QUICK PROFILE ONBOARDING (NAME + GOAL + LEVEL ONLY)
  // ==========================================================================
  if (!currentUser) {
    return (
      <div className="min-h-screen bg-gradient-to-br from-indigo-950 via-slate-900 to-indigo-900 flex flex-col justify-between p-4 md:p-6 font-sans">
        {/* Top Bar with Brand & Instant Native Language Switcher */}
        <div className="max-w-5xl w-full mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="w-10 h-10 rounded-xl bg-amber-400 text-indigo-950 flex items-center justify-center font-extrabold text-lg shadow-lg">
              УР
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-extrabold text-xl tracking-tight text-white">
                  UstozRus
                </span>
                <span className="text-[11px] font-bold px-2 py-0.5 rounded-full bg-white/15 text-amber-300">
                  A0 → C1
                </span>
              </div>
              <p className="text-xs text-indigo-200">{t.tagline}</p>
            </div>
          </div>

          <div className="flex items-center bg-white/10 backdrop-blur p-1 rounded-xl border border-white/15">
            {[
              { id: 'uz_lat', label: "Oʻzbek (Lotin)" },
              { id: 'uz_cyr', label: "Ўзбек (Кирилл)" },
              { id: 'tj', label: "Тоҷикӣ" }
            ].map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setLang(item.id);
                  setAuthError('');
                }}
                className={`px-3 py-1.5 rounded-lg text-xs font-bold transition-all ${
                  lang === item.id
                    ? 'bg-amber-400 text-indigo-950 shadow-sm'
                    : 'text-indigo-100 hover:text-white'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>
        </div>

        {/* Center Profile Setup Card */}
        <div className="max-w-5xl w-full mx-auto my-6 grid lg:grid-cols-12 gap-6 items-center">
          {/* Left Value Proposition Panel */}
          <div className="lg:col-span-6 text-white space-y-5 px-2">
            <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-white/10 border border-white/15 text-amber-300 text-xs font-bold">
              <Sparkles className="w-3.5 h-3.5" />
              <span>{t.auth.welcomeBadge}</span>
            </div>
            <h1 className="text-3xl md:text-4xl font-extrabold leading-tight">
              {t.auth.heroTitle}
            </h1>
            <p className="text-indigo-200 text-sm md:text-base leading-relaxed">
              {t.auth.heroSubtitle}
            </p>

            <div className="grid sm:grid-cols-2 gap-3 pt-2">
              <div className="p-3.5 rounded-2xl bg-white/10 border border-white/10">
                <div className="font-extrabold text-amber-300 text-sm">A0 → C1</div>
                <div className="text-xs text-indigo-100 mt-0.5">
                  24 интерактивных урока с озвучкой и цветными падежами
                </div>
              </div>
              <div className="p-3.5 rounded-2xl bg-white/10 border border-white/10">
                <div className="font-extrabold text-emerald-300 text-sm">Ustoz / Устод AI</div>
                <div className="text-xs text-indigo-100 mt-0.5">
                  Живой ИИ-репетитор с разбором ошибок на узбекском и таджикском
                </div>
              </div>
            </div>
          </div>

          {/* Right Quick Setup Form Card */}
          <div className="lg:col-span-6 bg-white rounded-3xl p-6 md:p-8 shadow-2xl border border-slate-200">
            <div className="flex items-center gap-2.5 mb-5">
              <div className="w-9 h-9 rounded-xl bg-indigo-100 text-indigo-900 flex items-center justify-center">
                <User className="w-5 h-5" />
              </div>
              <h2 className="text-lg font-extrabold text-slate-900">
                {t.auth.cardTitle}
              </h2>
            </div>

            {authError && (
              <div className="mb-4 p-3 rounded-xl bg-rose-50 border border-rose-300 text-rose-800 text-xs font-bold flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0 text-rose-600" />
                <span>{authError}</span>
              </div>
            )}

            <form onSubmit={handleCreateProfileSubmit} className="space-y-4">
              <div>
                <label className="block text-xs font-extrabold text-slate-700 mb-1.5">
                  {t.auth.nameLabel}
                </label>
                <input
                  type="text"
                  autoFocus
                  value={authName}
                  onChange={(e) => setAuthName(e.target.value)}
                  placeholder={t.auth.namePlaceholder}
                  className="w-full px-4 py-3 rounded-xl border border-slate-300 text-sm font-semibold focus:outline-none focus:border-indigo-700"
                />
              </div>

              {/* Goal Selection */}
              <div>
                <label className="block text-xs font-extrabold text-slate-700 mb-1.5">
                  {t.auth.goalLabel}
                </label>
                <div className="grid grid-cols-2 gap-2">
                  {[
                    { id: 'work', label: t.auth.goals.work },
                    { id: 'study', label: t.auth.goals.study },
                    { id: 'daily', label: t.auth.goals.daily },
                    { id: 'business', label: t.auth.goals.business }
                  ].map((g) => (
                    <button
                      key={g.id}
                      type="button"
                      onClick={() => setAuthGoal(g.id)}
                      className={`px-3 py-2.5 rounded-xl border text-xs font-bold text-left transition-all ${
                        authGoal === g.id
                          ? 'bg-indigo-50 border-indigo-700 text-indigo-950'
                          : 'bg-white border-slate-200 text-slate-600 hover:border-slate-300'
                      }`}
                    >
                      {g.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Starting Level */}
              <div>
                <label className="block text-xs font-extrabold text-slate-700 mb-1.5">
                  {t.auth.startLevelLabel}
                </label>
                <div className="grid grid-cols-6 gap-1.5">
                  {['A0', 'A1', 'A2', 'B1', 'B2', 'C1'].map((lvl) => (
                    <button
                      key={lvl}
                      type="button"
                      onClick={() => setAuthStartLevel(lvl)}
                      className={`py-2 rounded-xl border text-xs font-extrabold transition-all ${
                        authStartLevel === lvl
                          ? 'bg-indigo-900 text-white border-indigo-900'
                          : 'bg-slate-50 text-slate-700 border-slate-200 hover:border-indigo-400'
                      }`}
                    >
                      {lvl}
                    </button>
                  ))}
                </div>
              </div>

              <button
                type="submit"
                className="w-full py-3.5 rounded-2xl bg-emerald-600 hover:bg-emerald-500 text-white font-extrabold text-sm shadow-lg transition-all flex items-center justify-center gap-2"
              >
                <span>{t.auth.createAccountBtn}</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </form>
          </div>
        </div>

        <div className="text-center text-xs text-indigo-300/70">
          UstozRus EdTech Platform • {t.footer.founderBadge}:{' '}
          <span className="font-bold text-amber-300">{t.footer.founderName}</span> —{' '}
          {t.footer.founderRole} •{' '}
          <a href="mailto:shavkatbek0905@gmail.com" className="underline hover:text-white">
            shavkatbek0905@gmail.com
          </a>{' '}
          •{' '}
          <a href="tel:+79256841103" className="underline hover:text-white">
            +79256841103
          </a>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col font-sans">
      {/* ====================================================================
          TOP NAVIGATION BAR
      ==================================================================== */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-slate-200 shadow-sm">
        <div className="max-w-6xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          {/* Brand */}
          <div className="flex items-center gap-2.5">
            <div className="w-10 h-10 rounded-xl bg-indigo-900 text-white flex items-center justify-center font-extrabold text-lg shadow-md">
              УР
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-extrabold text-lg tracking-tight text-indigo-950">
                  UstozRus
                </span>
                <span className="text-[11px] font-bold px-2 py-0.5 rounded-full bg-indigo-100 text-indigo-800">
                  A0 → C1
                </span>
              </div>
              <p className="text-xs text-slate-500 hidden sm:block">{t.tagline}</p>
            </div>
          </div>

          {/* Native Language & Script Switcher */}
          <div className="flex items-center bg-slate-100 p-1 rounded-xl border border-slate-200">
            {[
              { id: 'uz_lat', label: "Oʻzbek (Lotin)" },
              { id: 'uz_cyr', label: "Ўзбек (Кирилл)" },
              { id: 'tj', label: "Тоҷикӣ" }
            ].map((item) => (
              <button
                key={item.id}
                onClick={() => setLang(item.id)}
                className={`px-2.5 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  lang === item.id
                    ? 'bg-indigo-900 text-white shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>

          {/* Gamification & Color-Coded Cases Toggle */}
          <div className="flex items-center gap-2 sm:gap-3">
            <button
              onClick={() => {
                setTempApiKey(apiKey);
                setShowKeyModal(true);
              }}
              title={t.tutor.apiKeyBtn}
              className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-bold border transition-all ${
                apiKey
                  ? 'bg-emerald-50 border-emerald-300 text-emerald-800'
                  : 'bg-amber-50 border-amber-300 text-amber-900 hover:bg-amber-100'
              }`}
            >
              <Key className="w-3.5 h-3.5" />
              <span>{apiKey ? t.tutor.apiKeySaved : t.tutor.apiKeyBtn}</span>
            </button>

            <button
              onClick={() => setShowVoiceModal(true)}
              title={t.tutor.voiceBtn}
              className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition-all ${
                useGeminiTts
                  ? 'bg-purple-50 border-purple-300 text-purple-900'
                  : 'bg-white border-slate-200 text-slate-700 hover:border-indigo-300'
              }`}
            >
              {isSpeakingAudio ? (
                <Loader2 className="w-3.5 h-3.5 text-indigo-600 animate-spin" />
              ) : (
                <AudioWaveform className="w-3.5 h-3.5 text-indigo-600" />
              )}
              <span className="hidden lg:inline">{t.tutor.voiceBtn}</span>
            </button>

            <button
              onClick={() => setShowCases(!showCases)}
              title={t.stats.casesHint}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold border transition-all ${
                showCases
                  ? 'bg-indigo-50 border-indigo-300 text-indigo-900'
                  : 'bg-white border-slate-200 text-slate-500'
              }`}
            >
              <Sparkles className="w-3.5 h-3.5 text-indigo-600" />
              <span className="hidden md:inline">{t.stats.casesToggle}</span>
              <span className="md:hidden">Падежи</span>
            </button>

            <div className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-amber-50 border border-amber-200 text-amber-700 font-bold text-xs">
              <Flame className="w-4 h-4 fill-amber-500 text-amber-500" />
              <span>
                {streak} {t.stats.streak}
              </span>
            </div>

            <div className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-700 font-bold text-xs">
              <Zap className="w-4 h-4 fill-emerald-500 text-emerald-500" />
              <span>
                {xp} {t.stats.xp}
              </span>
            </div>

            {/* Logged-in User Profile Pill */}
            <button
              type="button"
              onClick={() => setShowProfileModal(true)}
              title={t.auth.profileTitle}
              className="flex items-center gap-2 pl-2 pr-3 py-1.5 rounded-xl bg-indigo-900 hover:bg-indigo-800 text-white text-xs font-bold shadow-sm transition-all"
            >
              <span className="w-6 h-6 rounded-lg bg-amber-400 text-indigo-950 font-extrabold flex items-center justify-center uppercase">
                {currentUser.name?.charAt(0) || 'U'}
              </span>
              <span className="max-w-[100px] truncate">{currentUser.name}</span>
            </button>
          </div>
        </div>

        {/* Sub-navigation Tabs */}
        <div className="max-w-6xl mx-auto px-4 flex gap-2 border-t border-slate-100 bg-slate-50/70">
          {[
            { id: 'roadmap', icon: Map, label: t.tabs.roadmap },
            { id: 'tutor', icon: MessageSquare, label: t.tabs.tutor },
            { id: 'bridge', icon: Layers, label: t.tabs.bridge }
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id && !activeLesson;
            return (
              <button
                key={tab.id}
                onClick={() => {
                  setActiveLesson(null);
                  setActiveTab(tab.id);
                }}
                className={`flex items-center gap-2 px-4 py-2.5 text-sm font-bold border-b-2 transition-all ${
                  active
                    ? 'border-indigo-900 text-indigo-900 bg-white'
                    : 'border-transparent text-slate-500 hover:text-slate-800'
                }`}
              >
                <Icon className="w-4 h-4" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>
      </header>

      {/* ====================================================================
          MAIN CONTENT AREA (LESSON PLAYER / ROADMAP / AI TUTOR / BRIDGE)
      ==================================================================== */}
      <main className="flex-1 max-w-6xl w-full mx-auto px-4 py-6">
        {/* ------------------------------------------------------------------
            VIEW 1: INTERACTIVE LESSON PLAYER
        ------------------------------------------------------------------ */}
        {activeLesson ? (
          <div className="max-w-3xl mx-auto space-y-5">
            {/* Top Lesson Progress Bar */}
            <div className="flex items-center justify-between gap-4 bg-white p-4 rounded-2xl border border-slate-200 shadow-sm">
              <button
                type="button"
                onClick={() => setActiveLesson(null)}
                className="flex items-center gap-1.5 text-xs font-extrabold text-slate-600 hover:text-indigo-900"
              >
                <ChevronLeft className="w-4 h-4" />
                <span>{t.lesson.back}</span>
              </button>

              <div className="flex-1 h-2.5 bg-slate-100 rounded-full overflow-hidden">
                <div
                  className="h-full bg-emerald-500 transition-all duration-300"
                  style={{
                    width: `${
                      lessonFinished
                        ? 100
                        : Math.round(((stepIndex + 1) / activeLesson.steps.length) * 100)
                    }%`
                  }}
                />
              </div>

              <span className="text-xs font-extrabold text-indigo-900">
                +{activeLesson.xp} XP
              </span>
            </div>

            {lessonFinished ? (
              <div className="bg-white rounded-3xl p-8 border border-slate-200 shadow-lg text-center space-y-5">
                <div className="w-20 h-20 rounded-3xl bg-amber-100 text-amber-600 flex items-center justify-center mx-auto shadow-inner">
                  <Award className="w-11 h-11" />
                </div>
                <h2 className="text-2xl font-extrabold text-slate-900">
                  {t.lesson.lessonCompleteTitle}
                </h2>
                <p className="text-sm text-slate-600 max-w-md mx-auto">
                  {t.lesson.lessonCompleteSub}
                </p>
                <div className="inline-flex items-center gap-2 px-4 py-2 rounded-2xl bg-emerald-50 border border-emerald-200 text-emerald-700 font-extrabold text-sm">
                  <Zap className="w-4 h-4 fill-emerald-500" />
                  <span>+{activeLesson.xp} XP</span>
                </div>
                <div>
                  <button
                    type="button"
                    onClick={() => setActiveLesson(null)}
                    className="px-6 py-3.5 rounded-2xl bg-indigo-900 hover:bg-indigo-800 text-white font-extrabold text-sm shadow-md"
                  >
                    {t.lesson.back}
                  </button>
                </div>
              </div>
            ) : (
              (() => {
                const currentStep = activeLesson.steps[stepIndex];
                return (
                  <div className="space-y-4">
                    {/* Lesson Title & Linguistic Bridge Tip */}
                    <div className="bg-indigo-950 text-white rounded-3xl p-5 md:p-6 shadow-md space-y-3">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-bold uppercase tracking-wider text-amber-300">
                          {activeLesson.title[lang]}
                        </span>
                        <span className="text-xs font-bold px-2.5 py-0.5 rounded-full bg-white/10">
                          {stepIndex + 1} / {activeLesson.steps.length}
                        </span>
                      </div>
                      <div className="p-3.5 rounded-2xl bg-white/10 border border-white/15 text-xs md:text-sm text-indigo-100 leading-relaxed">
                        <div className="font-extrabold text-amber-300 mb-1 flex items-center gap-1.5">
                          <Globe className="w-4 h-4" />
                          <span>{t.lesson.grammarBridge}</span>
                        </div>
                        {activeLesson.grammarBridge[lang]}
                      </div>
                    </div>

                    {/* Step Exercise Card */}
                    <div className="bg-white rounded-3xl p-6 md:p-8 border border-slate-200 shadow-sm space-y-6">
                      {/* STEP TYPE 1: AUDIO CARD */}
                      {currentStep.type === 'audio_card' && (
                        <div className="space-y-5">
                          <p className="text-sm font-bold text-slate-600">
                            {currentStep.prompt[lang]}
                          </p>
                          <div className="p-5 rounded-2xl bg-slate-50 border border-slate-200 text-xl md:text-2xl font-extrabold text-slate-900">
                            <CaseText
                              tokens={currentStep.tokens}
                              showCases={showCases}
                              lang={lang}
                            />
                          </div>
                          <p className="text-sm md:text-base font-semibold text-indigo-900 bg-indigo-50/70 p-3.5 rounded-xl border border-indigo-100">
                            {currentStep.translation[lang]}
                          </p>
                          <div className="flex flex-wrap gap-3">
                            <button
                              type="button"
                              onClick={() => speakRussian(currentStep.russianText, 0.95)}
                              className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-indigo-900 hover:bg-indigo-800 text-white text-xs font-bold shadow-sm"
                            >
                              <Volume2 className="w-4 h-4" />
                              <span>{t.lesson.listenNormal}</span>
                            </button>
                            <button
                              type="button"
                              onClick={() => speakRussian(currentStep.russianText, 0.65)}
                              className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-800 text-xs font-bold"
                            >
                              <Volume2 className="w-4 h-4" />
                              <span>{t.lesson.listenSlow}</span>
                            </button>
                          </div>
                        </div>
                      )}

                      {/* STEP TYPE 2: MULTIPLE CHOICE */}
                      {currentStep.type === 'multiple_choice' && (
                        <div className="space-y-4">
                          <h3 className="text-base md:text-lg font-extrabold text-slate-900">
                            {currentStep.question[lang]}
                          </h3>
                          <div className="space-y-2.5">
                            {currentStep.options.map((opt) => {
                              const isSelected = selectedOption === opt.id;
                              let btnClass =
                                'border-slate-200 bg-white hover:border-indigo-400 text-slate-800';
                              if (stepStatus !== 'idle') {
                                if (opt.id === currentStep.correctId) {
                                  btnClass =
                                    'border-emerald-500 bg-emerald-50 text-emerald-950';
                                } else if (isSelected) {
                                  btnClass =
                                    'border-rose-500 bg-rose-50 text-rose-950';
                                }
                              } else if (isSelected) {
                                btnClass =
                                  'border-indigo-900 bg-indigo-50 text-indigo-950';
                              }
                              return (
                                <div
                                  key={opt.id}
                                  className={`w-full rounded-2xl border-2 transition-all flex items-center justify-between overflow-hidden ${btnClass}`}
                                >
                                  <button
                                    type="button"
                                    disabled={stepStatus !== 'idle'}
                                    onClick={() => setSelectedOption(opt.id)}
                                    className="flex-1 p-4 text-left text-sm font-bold"
                                  >
                                    {opt.text}
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => speakRussian(opt.text, 0.95)}
                                    title="Слушать"
                                    className="p-3 mr-1.5 rounded-xl hover:bg-black/5 text-slate-500 shrink-0"
                                  >
                                    <Volume2 className="w-4 h-4" />
                                  </button>
                                </div>
                              );
                            })}
                          </div>
                        </div>
                      )}

                      {/* STEP TYPE 3: SENTENCE BUILDER */}
                      {currentStep.type === 'sentence_builder' && (
                        <div className="space-y-4">
                          <h3 className="text-base md:text-lg font-extrabold text-slate-900">
                            {currentStep.question[lang]}
                          </h3>

                          {/* Assembled Sentence Box */}
                          <div className="min-h-[64px] p-3.5 rounded-2xl bg-slate-50 border-2 border-dashed border-slate-300 flex flex-wrap items-center gap-2">
                            {builtWords.map((w, idx) => (
                              <button
                                key={`${w}-${idx}`}
                                type="button"
                                disabled={stepStatus !== 'idle'}
                                onClick={() =>
                                  setBuiltWords((prev) =>
                                    prev.filter((_, i) => i !== idx)
                                  )
                                }
                                className="px-3.5 py-2 rounded-xl bg-indigo-900 text-white text-sm font-bold shadow-sm hover:bg-indigo-800"
                              >
                                {w}
                              </button>
                            ))}
                            {builtWords.length > 0 && stepStatus === 'idle' && (
                              <button
                                type="button"
                                onClick={() => setBuiltWords([])}
                                className="ml-auto text-xs font-bold text-slate-500 hover:text-rose-600 flex items-center gap-1"
                              >
                                <RotateCcw className="w-3.5 h-3.5" />
                                <span>{t.lesson.clear}</span>
                              </button>
                            )}
                          </div>

                          {/* Word Bank */}
                          <div className="flex flex-wrap gap-2 pt-1">
                            {currentStep.words.map((word, idx) => {
                              const usedCount = builtWords.filter((w) => w === word).length;
                              const totalAvailable = currentStep.words.filter(
                                (w) => w === word
                              ).length;
                              const isUsed = usedCount >= totalAvailable;
                              return (
                                <button
                                  key={`${word}-${idx}`}
                                  type="button"
                                  disabled={isUsed || stepStatus !== 'idle'}
                                  onClick={() => {
                                    setBuiltWords((prev) => [...prev, word]);
                                    speakRussian(word, 1.0);
                                  }}
                                  className={`px-4 py-2.5 rounded-xl border-2 text-sm font-bold transition-all ${
                                    isUsed
                                      ? 'bg-slate-100 border-slate-200 text-slate-300 cursor-not-allowed'
                                      : 'bg-white border-slate-300 text-slate-900 hover:border-indigo-600 shadow-sm'
                                  }`}
                                >
                                  {word}
                                </button>
                              );
                            })}
                          </div>
                        </div>
                      )}

                      {/* STEP TYPE 4: FILL IN THE BLANK */}
                      {currentStep.type === 'fill_blank' && (
                        <div className="space-y-4">
                          <h3 className="text-base md:text-lg font-extrabold text-slate-900">
                            {currentStep.question[lang]}
                          </h3>
                          <div className="p-5 rounded-2xl bg-slate-50 border border-slate-200 text-base md:text-lg font-bold text-slate-900 flex flex-wrap items-center gap-2">
                            <span>{currentStep.sentenceBefore}</span>
                            <input
                              type="text"
                              disabled={stepStatus !== 'idle'}
                              value={blankInput}
                              onChange={(e) => setBlankInput(e.target.value)}
                              placeholder="..."
                              className="px-3 py-1.5 rounded-xl border-2 border-indigo-400 bg-white text-indigo-950 font-extrabold w-40 focus:outline-none focus:border-indigo-700"
                            />
                            <span>{currentStep.sentenceAfter}</span>
                          </div>
                        </div>
                      )}

                      {/* Feedback Banner */}
                      {stepStatus !== 'idle' && (
                        <div
                          className={`p-4 rounded-2xl border flex items-start gap-3 ${
                            stepStatus === 'correct'
                              ? 'bg-emerald-50 border-emerald-300 text-emerald-950'
                              : 'bg-rose-50 border-rose-300 text-rose-950'
                          }`}
                        >
                          {stepStatus === 'correct' ? (
                            <CheckCircle2 className="w-5 h-5 text-emerald-600 shrink-0 mt-0.5" />
                          ) : (
                            <XCircle className="w-5 h-5 text-rose-600 shrink-0 mt-0.5" />
                          )}
                          <div className="text-xs md:text-sm space-y-1">
                            <div className="font-extrabold">
                              {stepStatus === 'correct'
                                ? t.lesson.correct
                                : t.lesson.incorrect}
                            </div>
                            <p>{currentStep.explanation?.[lang]}</p>
                          </div>
                        </div>
                      )}

                      {/* Bottom Action Button */}
                      <div className="pt-2 flex justify-end">
                        {currentStep.type === 'audio_card' || stepStatus !== 'idle' ? (
                          <button
                            type="button"
                            onClick={handleNextStep}
                            className="px-6 py-3 rounded-2xl bg-emerald-600 hover:bg-emerald-500 text-white font-extrabold text-sm shadow-md flex items-center gap-2"
                          >
                            <span>
                              {stepIndex + 1 === activeLesson.steps.length
                                ? t.lesson.finishLesson
                                : t.lesson.nextStep}
                            </span>
                            <ArrowRight className="w-4 h-4" />
                          </button>
                        ) : (
                          <button
                            type="button"
                            onClick={handleCheckStep}
                            className="px-6 py-3 rounded-2xl bg-indigo-900 hover:bg-indigo-800 text-white font-extrabold text-sm shadow-md"
                          >
                            {t.lesson.checkAnswer}
                          </button>
                        )}
                      </div>
                    </div>
                  </div>
                );
              })()
            )}
          </div>
        ) : activeTab === 'roadmap' ? (
          /* ----------------------------------------------------------------
              VIEW 2: CURRICULUM ROADMAP (A0 -> C1, ALL 24 LESSONS OPEN)
          ---------------------------------------------------------------- */
          <div className="space-y-6">
            {/* Title & Level Quick Filter */}
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
              <div>
                <h1 className="text-2xl font-extrabold text-slate-900">
                  {t.roadmap.title}
                </h1>
                <p className="text-sm text-slate-500">{t.roadmap.subtitle}</p>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {['ALL', 'A0', 'A1', 'A2', 'B1', 'B2', 'C1'].map((lvl) => (
                  <button
                    key={lvl}
                    type="button"
                    onClick={() => setSelectedLevelFilter(lvl)}
                    className={`px-3 py-1.5 rounded-xl text-xs font-extrabold border transition-all ${
                      selectedLevelFilter === lvl
                        ? 'bg-indigo-900 text-white border-indigo-900 shadow-sm'
                        : 'bg-white text-slate-700 border-slate-200 hover:border-indigo-400'
                    }`}
                  >
                    {lvl === 'ALL' ? 'A0 → C1' : lvl}
                  </button>
                ))}
              </div>
            </div>

            {roadmapError && (
              <div className="p-4 rounded-2xl bg-rose-50 border border-rose-300 text-rose-900 text-xs font-bold flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0" />
                  <span>{roadmapError}</span>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setTempApiKey(apiKey);
                    setShowKeyModal(true);
                  }}
                  className="px-3 py-1.5 rounded-xl bg-rose-700 text-white text-xs font-bold"
                >
                  {t.tutor.apiKeyBtn}
                </button>
              </div>
            )}

            {/* Stages List */}
            <div className="space-y-6">
              {FULL_CURRICULUM_STAGES.filter(
                (st) => selectedLevelFilter === 'ALL' || st.level === selectedLevelFilter
              ).map((stage) => {
                const allLessons = [
                  ...stage.lessons,
                  ...(customLessonsByStage[stage.id] || [])
                ];
                return (
                  <div
                    key={stage.id}
                    className="bg-white rounded-3xl border border-slate-200 shadow-sm overflow-hidden"
                  >
                    {/* Stage Banner */}
                    <div className="p-5 md:p-6 border-b border-slate-100 flex flex-wrap items-center justify-between gap-4">
                      <div className="flex items-start gap-4">
                        <div
                          className={`w-12 h-12 rounded-2xl bg-gradient-to-br ${stage.color} text-white font-extrabold text-lg flex items-center justify-center shadow-md shrink-0`}
                        >
                          {stage.level}
                        </div>
                        <div>
                          <h2 className="text-lg font-extrabold text-slate-900">
                            {stage.title[lang]}
                          </h2>
                          <p className="text-xs md:text-sm text-slate-600 mt-0.5">
                            {stage.desc[lang]}
                          </p>
                        </div>
                      </div>

                      <div className="flex items-center gap-2">
                        <span className="text-xs font-bold px-3 py-1.5 rounded-xl bg-slate-100 text-slate-700">
                          {allLessons.length} {t.roadmap.lessonsCount}
                        </span>
                        <button
                          type="button"
                          disabled={generatingStageId === stage.id}
                          onClick={() => handleGenerateExtraLesson(stage)}
                          className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-indigo-50 hover:bg-indigo-100 text-indigo-900 border border-indigo-200 text-xs font-extrabold transition-all"
                        >
                          {generatingStageId === stage.id ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          ) : (
                            <Sparkles className="w-3.5 h-3.5" />
                          )}
                          <span>
                            {lang === 'tj'
                              ? '+ Дарси нав (AI)'
                              : lang === 'uz_cyr'
                              ? '+ Янги дарс (AI)'
                              : '+ Yangi dars (AI)'}
                          </span>
                        </button>
                      </div>
                    </div>

                    {/* Lessons Grid */}
                    <div className="p-5 md:p-6 grid sm:grid-cols-2 lg:grid-cols-3 gap-3 bg-slate-50/50">
                      {allLessons.map((lesson) => {
                        const isDone = completedLessons.includes(lesson.id);
                        return (
                          <button
                            key={lesson.id}
                            type="button"
                            onClick={() => openLesson(lesson)}
                            className={`p-4 rounded-2xl border-2 text-left transition-all flex items-center justify-between gap-3 group ${
                              isDone
                                ? 'bg-emerald-50/60 border-emerald-300 hover:border-emerald-500'
                                : 'bg-white border-slate-200 hover:border-indigo-600 shadow-xs'
                            }`}
                          >
                            <div className="space-y-1">
                              <div className="font-extrabold text-sm text-slate-900 group-hover:text-indigo-900">
                                {lesson.title[lang]}
                              </div>
                              <div className="flex items-center gap-2 text-xs font-bold">
                                <span className="text-emerald-700">+{lesson.xp} XP</span>
                                {isDone && (
                                  <span className="px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-800 text-[10px]">
                                    {t.roadmap.completed} ✓
                                  </span>
                                )}
                              </div>
                            </div>

                            <div
                              className={`w-9 h-9 rounded-xl flex items-center justify-center shrink-0 transition-all ${
                                isDone
                                  ? 'bg-emerald-600 text-white'
                                  : 'bg-indigo-50 text-indigo-900 group-hover:bg-indigo-900 group-hover:text-white'
                              }`}
                            >
                              {isDone ? (
                                <Check className="w-4 h-4" />
                              ) : (
                                <Play className="w-4 h-4 fill-current" />
                              )}
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        ) : activeTab === 'tutor' ? (
          /* ----------------------------------------------------------------
              VIEW 3: USTOZ / УСТОД AI ROLEPLAY TUTOR
          ---------------------------------------------------------------- */
          <div className="max-w-4xl mx-auto bg-white rounded-3xl border border-slate-200 shadow-sm overflow-hidden flex flex-col h-[76vh]">
            {/* Tutor Header & Scenario Picker */}
            <div className="p-4 md:p-5 border-b border-slate-200 bg-slate-50 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base md:text-lg font-extrabold text-slate-900">
                    {t.tutor.title}
                  </h2>
                  <p className="text-xs text-slate-500">{t.tutor.subtitle}</p>
                </div>

                <span
                  className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-extrabold ${
                    apiKey
                      ? 'bg-emerald-100 text-emerald-800'
                      : 'bg-amber-100 text-amber-800'
                  }`}
                >
                  {apiKey ? (
                    <>
                      <Wifi className="w-3.5 h-3.5" />
                      <span>{t.tutor.apiKeySaved}</span>
                    </>
                  ) : (
                    <>
                      <WifiOff className="w-3.5 h-3.5" />
                      <span>{t.tutor.demoModeBadge}</span>
                    </>
                  )}
                </span>
              </div>

              {/* Scenario Buttons */}
              <div className="flex flex-wrap gap-2">
                {TUTOR_SCENARIOS.map((sc) => {
                  const Icon = sc.icon;
                  const active = selectedScenario.id === sc.id;
                  return (
                    <button
                      key={sc.id}
                      type="button"
                      onClick={() => setSelectedScenario(sc)}
                      className={`flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-bold border transition-all ${
                        active
                          ? 'bg-indigo-900 text-white border-indigo-900 shadow-sm'
                          : 'bg-white text-slate-700 border-slate-200 hover:border-indigo-400'
                      }`}
                    >
                      <Icon className="w-3.5 h-3.5" />
                      <span>{sc.title[lang]}</span>
                    </button>
                  );
                })}
              </div>

              {/* Inline API Key Quick Connect Bar if key is not set */}
              {!apiKey && (
                <div className="p-3 rounded-2xl bg-amber-50 border border-amber-200 flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
                  <span className="text-xs font-semibold text-amber-950 flex-1">
                    {t.tutor.inlineKeyBanner}
                  </span>
                  <div className="flex gap-2">
                    <input
                      type="password"
                      value={inlineKeyInput}
                      onChange={(e) => setInlineKeyInput(e.target.value)}
                      placeholder="AIzaSy..."
                      className="px-3 py-1.5 rounded-xl border border-amber-300 bg-white text-xs w-44 focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        const clean = inlineKeyInput.trim();
                        if (!clean) return;
                        setApiKey(clean);
                        safeStorage.set('ustozrus_gemini_api_key', clean);
                        setInlineKeyInput('');
                      }}
                      className="px-3.5 py-1.5 rounded-xl bg-indigo-900 text-white text-xs font-bold hover:bg-indigo-800"
                    >
                      {t.tutor.saveKey}
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* Chat Messages Stream */}
            <div className="flex-1 overflow-y-auto p-4 md:p-6 space-y-4 bg-slate-50/40">
              {chatHistory.map((msg) => {
                if (msg.role === 'user') {
                  return (
                    <div key={msg.id} className="flex justify-end">
                      <div className="max-w-[80%] px-4 py-3 rounded-2xl rounded-br-sm bg-indigo-900 text-white text-sm font-medium shadow-sm">
                        {msg.text}
                      </div>
                    </div>
                  );
                }

                if (msg.isError) {
                  return (
                    <div
                      key={msg.id}
                      className="max-w-[85%] p-4 rounded-2xl bg-rose-50 border border-rose-300 text-rose-900 text-xs space-y-2.5"
                    >
                      <div className="font-extrabold flex items-center gap-1.5">
                        <AlertTriangle className="w-4 h-4 text-rose-600" />
                        <span>{t.tutor.apiErrorTitle}</span>
                      </div>
                      <p>{msg.errorMessage}</p>
                      <div className="flex flex-wrap gap-2">
                        {msg.failedUserText && (
                          <button
                            type="button"
                            onClick={() => {
                              setChatHistory((prev) => prev.filter((m) => m.id !== msg.id));
                              setUserMessage(msg.failedUserText);
                            }}
                            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-indigo-900 text-white font-bold"
                          >
                            <RotateCcw className="w-3.5 h-3.5" />
                            <span>Повторить</span>
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => {
                            setTempApiKey(apiKey);
                            setShowKeyModal(true);
                          }}
                          className="px-3 py-1.5 rounded-xl bg-rose-700 text-white font-bold"
                        >
                          {t.tutor.apiKeyBtn}
                        </button>
                      </div>
                    </div>
                  );
                }

                const showTr = Boolean(visibleTranslations[msg.id]);
                return (
                  <div key={msg.id} className="max-w-[88%] space-y-2">
                    <div className="p-4 rounded-2xl rounded-bl-sm bg-white border border-slate-200 shadow-xs space-y-2.5">
                      <div className="text-sm md:text-base font-bold text-slate-900">
                        {msg.tokens ? (
                          <CaseText
                            tokens={msg.tokens}
                            showCases={showCases}
                            lang={lang}
                          />
                        ) : (
                          msg.russian
                        )}
                      </div>

                      {showTr && msg.translation && (
                        <div className="text-xs font-medium text-indigo-900 bg-indigo-50/70 p-2.5 rounded-xl">
                          {msg.translation}
                        </div>
                      )}

                      <div className="flex flex-wrap items-center gap-2 pt-1">
                        <button
                          type="button"
                          onClick={() => speakRussian(msg.russian, 0.95)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-bold"
                        >
                          <Volume2 className="w-3.5 h-3.5" />
                          <span>Слушать</span>
                        </button>
                        {msg.translation && (
                          <button
                            type="button"
                            onClick={() =>
                              setVisibleTranslations((prev) => ({
                                ...prev,
                                [msg.id]: !prev[msg.id]
                              }))
                            }
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-indigo-50 hover:bg-indigo-100 text-indigo-800 text-xs font-bold"
                          >
                            {showTr ? (
                              <EyeOff className="w-3.5 h-3.5" />
                            ) : (
                              <Eye className="w-3.5 h-3.5" />
                            )}
                            <span>
                              {showTr
                                ? t.tutor.hideTranslation
                                : t.tutor.showTranslation}
                            </span>
                          </button>
                        )}
                      </div>
                    </div>

                    {msg.correctionExplanation && (
                      <div
                        className={`p-3 rounded-2xl border text-xs leading-relaxed ${
                          msg.hasMistakes
                            ? 'bg-amber-50 border-amber-300 text-amber-950'
                            : 'bg-emerald-50 border-emerald-200 text-emerald-950'
                        }`}
                      >
                        <div className="font-extrabold mb-0.5 flex items-center gap-1.5">
                          <Info className="w-3.5 h-3.5" />
                          <span>
                            {msg.hasMistakes
                              ? t.tutor.grammarCheck
                              : t.tutor.perfectSentence}
                          </span>
                        </div>
                        <p>{msg.correctionExplanation}</p>
                      </div>
                    )}
                  </div>
                );
              })}

              {isAiLoading && (
                <div className="flex items-center gap-3 p-3 rounded-2xl bg-white border border-slate-200 w-fit text-xs font-bold text-indigo-900">
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>Ustoz AI печатает... ({loadingSeconds}s)</span>
                  <button
                    type="button"
                    onClick={() => abortControllerRef.current?.abort()}
                    className="px-2 py-0.5 rounded-lg bg-rose-100 text-rose-700"
                  >
                    Стоп
                  </button>
                </div>
              )}

              <div ref={chatEndRef} />
            </div>

            {/* Bottom Chat Input Form */}
            <form
              onSubmit={handleSendMessage}
              className="p-3.5 border-t border-slate-200 bg-white flex items-center gap-2"
            >
              <button
                type="button"
                onClick={startVoiceInput}
                title="Голосовой ввод (ru-RU)"
                className={`p-3 rounded-2xl border transition-all ${
                  isListeningMic
                    ? 'bg-rose-600 text-white border-rose-600 animate-pulse'
                    : 'bg-slate-100 text-slate-700 border-slate-200 hover:bg-slate-200'
                }`}
              >
                <Mic className="w-5 h-5" />
              </button>

              <input
                type="text"
                value={userMessage}
                onChange={(e) => setUserMessage(e.target.value)}
                placeholder={t.tutor.inputPlaceholder}
                className="flex-1 px-4 py-3 rounded-2xl border border-slate-300 text-sm focus:outline-none focus:border-indigo-700"
              />

              <button
                type="submit"
                disabled={!userMessage.trim() || isAiLoading}
                className="p-3.5 rounded-2xl bg-indigo-900 hover:bg-indigo-800 disabled:opacity-40 text-white shadow-sm transition-all"
              >
                <Send className="w-5 h-5" />
              </button>
            </form>
          </div>
        ) : (
          /* ----------------------------------------------------------------
              VIEW 4: LINGUISTIC BRIDGE & SHARED WORDS / FALSE FRIENDS
          ---------------------------------------------------------------- */
          <div className="space-y-8">
            <div>
              <h1 className="text-2xl font-extrabold text-slate-900">
                {t.bridge.title}
              </h1>
              <p className="text-sm text-slate-500">{t.bridge.subtitle}</p>
            </div>

            {/* 6 Color-Coded Russian Cases Reference */}
            <div className="space-y-3">
              <h2 className="text-lg font-extrabold text-slate-900">
                {t.bridge.casesTitle}
              </h2>
              <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
                {Object.entries(CASE_STYLES).map(([key, c]) => (
                  <div
                    key={key}
                    className={`p-4 rounded-2xl border-2 space-y-1.5 ${c.bg}`}
                  >
                    <div className="font-extrabold text-sm">{c.nameRu}</div>
                    <div className="text-xs font-semibold opacity-90">
                      {lang === 'tj'
                        ? c.nameTj
                        : lang === 'uz_cyr'
                        ? c.nameUzCyr
                        : c.nameUzLat}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Shared Words & False Friends Cards */}
            <div className="space-y-3">
              <h2 className="text-lg font-extrabold text-slate-900">
                {t.bridge.wordsTitle}
              </h2>
              <div className="grid md:grid-cols-2 gap-4">
                {SHARED_WORDS.map((item, idx) => (
                  <div
                    key={idx}
                    className="bg-white p-5 rounded-2xl border border-slate-200 shadow-xs space-y-2.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2.5">
                        <span className="text-lg font-extrabold text-indigo-950">
                          {item.ru}
                        </span>
                        <button
                          type="button"
                          onClick={() => speakRussian(item.ru, 0.9)}
                          className="p-1.5 rounded-lg bg-slate-100 hover:bg-indigo-100 text-indigo-900"
                        >
                          <Volume2 className="w-4 h-4" />
                        </button>
                      </div>
                      <span
                        className={`text-[11px] font-extrabold px-2.5 py-0.5 rounded-full ${
                          item.type === 'false_friend'
                            ? 'bg-rose-100 text-rose-800'
                            : 'bg-emerald-100 text-emerald-800'
                        }`}
                      >
                        {item.type === 'false_friend'
                          ? 'Soxta doʻst / Дӯсти дурӯғин'
                          : 'Umumiy soʻz / Калимаи муштарак'}
                      </span>
                    </div>

                    <div className="text-xs font-bold text-slate-600">
                      OʻZ: {item.uzLat} ({item.uzCyr}) • TJ: {item.tj}
                    </div>

                    <p className="text-xs text-slate-700 bg-slate-50 p-3 rounded-xl border border-slate-100 leading-relaxed">
                      {item.note[lang]}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </main>

      {/* ====================================================================
          PROJECT FOUNDER & SUPPORT FOOTER
      ==================================================================== */}
      <footer className="mt-12 bg-gradient-to-br from-indigo-950 via-slate-900 to-indigo-950 text-white border-t border-indigo-900">
        <div className="max-w-6xl mx-auto px-4 py-10 space-y-8">
          <div className="grid lg:grid-cols-12 gap-6 items-stretch">
            {/* Left: Founder Signature Card */}
            <div className="lg:col-span-6 bg-white/5 border border-white/10 rounded-3xl p-6 flex flex-col justify-between space-y-4">
              <div className="flex items-start gap-4">
                <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-amber-300 to-amber-500 text-indigo-950 flex items-center justify-center font-extrabold text-xl shadow-lg shrink-0">
                  <Code2 className="w-7 h-7" />
                </div>
                <div className="space-y-1.5">
                  <span className="inline-flex items-center gap-1.5 text-[11px] font-extrabold uppercase tracking-wider px-3 py-1 rounded-full bg-amber-400/15 text-amber-300 border border-amber-400/30">
                    {t.footer.founderBadge}
                  </span>
                  <h3 className="text-lg md:text-xl font-extrabold text-white leading-snug">
                    {t.footer.founderName}
                  </h3>
                  <p className="text-xs md:text-sm text-amber-200/90 font-bold">
                    {t.footer.founderRole}
                  </p>
                </div>
              </div>

              <p className="text-xs md:text-sm text-indigo-200 leading-relaxed pt-2 border-t border-white/10">
                {t.footer.missionText}
              </p>
            </div>

            {/* Right: Project Support, Direct Contacts & Quick Feedback */}
            <div className="lg:col-span-6 bg-white/10 border border-white/15 rounded-3xl p-6 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-amber-300 font-extrabold text-xs uppercase tracking-wider">
                  <HeartHandshake className="w-4 h-4" />
                  <span>{t.footer.supportTitle}</span>
                </div>
                <span className="text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-400/30">
                  24/7 Direct
                </span>
              </div>

              <p className="text-xs text-indigo-100 leading-relaxed">
                {t.footer.supportDesc}
              </p>

              {/* Contact Cards with One-Click Copy */}
              <div className="grid sm:grid-cols-2 gap-2.5">
                <div className="flex items-center justify-between gap-2 p-2.5 rounded-2xl bg-slate-900/70 border border-white/10">
                  <a
                    href="mailto:shavkatbek0905@gmail.com"
                    className="flex items-center gap-2 text-xs font-extrabold text-white hover:text-amber-300 truncate"
                  >
                    <Mail className="w-4 h-4 text-amber-400 shrink-0" />
                    <span className="truncate">shavkatbek0905@gmail.com</span>
                  </a>
                  <button
                    type="button"
                    onClick={() => handleCopyContact('shavkatbek0905@gmail.com', 'email')}
                    title={t.footer.copyBtn}
                    className="px-2.5 py-1 rounded-xl bg-white/10 hover:bg-white/20 text-[11px] font-bold text-indigo-100 shrink-0 flex items-center gap-1"
                  >
                    <Copy className="w-3 h-3" />
                    <span>{copiedContact === 'email' ? t.footer.copiedBtn : t.footer.copyBtn}</span>
                  </button>
                </div>

                <div className="flex items-center justify-between gap-2 p-2.5 rounded-2xl bg-slate-900/70 border border-white/10">
                  <a
                    href="tel:+79256841103"
                    className="flex items-center gap-2 text-xs font-extrabold text-emerald-300 hover:text-emerald-200"
                  >
                    <Phone className="w-4 h-4 text-emerald-400 shrink-0" />
                    <span>+79256841103</span>
                  </a>
                  <button
                    type="button"
                    onClick={() => handleCopyContact('+79256841103', 'phone')}
                    title={t.footer.copyBtn}
                    className="px-2.5 py-1 rounded-xl bg-white/10 hover:bg-white/20 text-[11px] font-bold text-indigo-100 shrink-0 flex items-center gap-1"
                  >
                    <Copy className="w-3 h-3" />
                    <span>{copiedContact === 'phone' ? t.footer.copiedBtn : t.footer.copyBtn}</span>
                  </button>
                </div>
              </div>

              {/* Quick Feedback / Support Message Form */}
              <form onSubmit={handleSendSupportNote} className="flex flex-col sm:flex-row gap-2 pt-1">
                <div className="relative flex-1">
                  <MessageCircle className="w-4 h-4 text-indigo-300 absolute left-3.5 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={supportMessage}
                    onChange={(e) => setSupportMessage(e.target.value)}
                    placeholder={t.footer.feedbackPlaceholder}
                    className="w-full pl-9 pr-3.5 py-2.5 rounded-xl bg-white/10 border border-white/15 text-xs text-white placeholder:text-indigo-300 focus:outline-none focus:border-amber-400"
                  />
                </div>
                <button
                  type="submit"
                  className="px-4 py-2.5 rounded-xl bg-amber-400 hover:bg-amber-300 text-indigo-950 font-extrabold text-xs shadow-sm transition-all shrink-0"
                >
                  {t.footer.sendFeedbackBtn}
                </button>
              </form>

              {supportSentNotice && (
                <div className="text-xs font-bold text-emerald-300 flex items-center gap-1.5">
                  <CheckCircle2 className="w-4 h-4" />
                  <span>{t.footer.feedbackSent}</span>
                </div>
              )}
            </div>
          </div>

          {/* Bottom Copyright Line */}
          <div className="pt-4 border-t border-white/10 flex flex-wrap items-center justify-between gap-2 text-xs text-indigo-300/80">
            <span>© {new Date().getFullYear()} UstozRus (A0 → C1). Все права защищены.</span>
            <span>
              Основатель и разработчик: <strong className="text-white">Abdulkhamidov Shavkatbek Shukhratbek ugli</strong>
            </span>
          </div>
        </div>
      </footer>

      {/* ====================================================================
          USER PROFILE & LOGOUT MODAL
      ==================================================================== */}
      {showProfileModal && (
        <div className="fixed inset-0 z-50 bg-slate-950/60 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-white rounded-3xl max-w-md w-full p-6 shadow-2xl border border-slate-200 space-y-5">
            <div className="flex items-center gap-3.5">
              <div className="w-14 h-14 rounded-2xl bg-indigo-900 text-amber-400 font-extrabold text-2xl flex items-center justify-center uppercase shadow">
                {currentUser.name?.charAt(0) || 'U'}
              </div>
              <div>
                <h3 className="text-lg font-extrabold text-slate-900">
                  {currentUser.name}
                </h3>
                <span className="inline-flex items-center gap-1 mt-1 px-2.5 py-0.5 rounded-full bg-indigo-50 text-indigo-800 text-xs font-bold">
                  <Target className="w-3.5 h-3.5" />
                  <span>{t.auth.goals[currentUser.goal] || t.auth.goals.work}</span>
                </span>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              <div className="p-3 rounded-2xl bg-emerald-50 border border-emerald-200 text-center">
                <div className="text-lg font-extrabold text-emerald-700">{xp}</div>
                <div className="text-[11px] font-bold text-emerald-900">XP</div>
              </div>
              <div className="p-3 rounded-2xl bg-amber-50 border border-amber-200 text-center">
                <div className="text-lg font-extrabold text-amber-700">{streak}</div>
                <div className="text-[11px] font-bold text-amber-900">
                  {t.stats.streak}
                </div>
              </div>
              <div className="p-3 rounded-2xl bg-indigo-50 border border-indigo-200 text-center">
                <div className="text-lg font-extrabold text-indigo-800">
                  {completedLessons.length}
                </div>
                <div className="text-[11px] font-bold text-indigo-900">
                  {t.auth.completedLessonsLabel}
                </div>
              </div>
            </div>

            <div className="flex items-center justify-between pt-2 border-t border-slate-100">
              <button
                type="button"
                onClick={handleLogout}
                className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-rose-50 hover:bg-rose-100 text-rose-700 text-xs font-extrabold transition-all"
              >
                <LogOut className="w-4 h-4" />
                <span>{t.auth.logoutBtn}</span>
              </button>

              <button
                type="button"
                onClick={() => setShowProfileModal(false)}
                className="px-5 py-2.5 rounded-xl bg-indigo-900 text-white text-xs font-bold hover:bg-indigo-800"
              >
                OK
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ====================================================================
          VOICE SETTINGS MODAL (NATURAL RUSSIAN & GEMINI STUDIO TTS)
      ==================================================================== */}
      {showVoiceModal && (
        <div className="fixed inset-0 z-50 bg-slate-950/60 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-white rounded-3xl max-w-md w-full p-6 shadow-2xl border border-slate-200 space-y-4">
            <h3 className="text-lg font-extrabold text-slate-900 flex items-center gap-2">
              <AudioWaveform className="w-5 h-5 text-indigo-900" />
              <span>{t.tutor.voiceModalTitle}</span>
            </h3>

            {/* Option 1: Gemini Studio AI Voice */}
            <div
              onClick={() => {
                setUseGeminiTts(true);
                safeStorage.set('ustozrus_use_gemini_tts', 'true');
              }}
              className={`p-4 rounded-2xl border-2 cursor-pointer transition-all space-y-2 ${
                useGeminiTts
                  ? 'border-indigo-900 bg-indigo-50/70'
                  : 'border-slate-200 hover:border-slate-300'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-bold text-sm text-indigo-950">
                  {t.tutor.voiceGeminiLabel}
                </span>
                <span className="text-[10px] font-extrabold px-2 py-0.5 rounded-full bg-indigo-900 text-white">
                  HD AI
                </span>
              </div>
              <div className="flex gap-2 pt-1">
                {[
                  { id: 'Kore', label: 'Kore (Женский, чёткий)' },
                  { id: 'Puck', label: 'Puck (Мужской, живой)' },
                  { id: 'Aoede', label: 'Aoede (Мягкий)' }
                ].map((gv) => (
                  <button
                    key={gv.id}
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      setGeminiVoiceName(gv.id);
                      setUseGeminiTts(true);
                      safeStorage.set('ustozrus_use_gemini_tts', 'true');
                    }}
                    className={`px-2.5 py-1 rounded-lg text-xs font-semibold border ${
                      geminiVoiceName === gv.id && useGeminiTts
                        ? 'bg-indigo-900 text-white border-indigo-900'
                        : 'bg-white text-slate-700 border-slate-200'
                    }`}
                  >
                    {gv.id}
                  </button>
                ))}
              </div>
            </div>

            {/* Option 2: System / Browser Russian Voice */}
            <div
              onClick={() => {
                setUseGeminiTts(false);
                safeStorage.set('ustozrus_use_gemini_tts', 'false');
              }}
              className={`p-4 rounded-2xl border-2 cursor-pointer transition-all space-y-2 ${
                !useGeminiTts
                  ? 'border-indigo-900 bg-indigo-50/70'
                  : 'border-slate-200 hover:border-slate-300'
              }`}
            >
              <div className="font-bold text-sm text-slate-900">
                {t.tutor.voiceBrowserLabel}
              </div>
              {ruVoices.length > 0 ? (
                <select
                  value={selectedVoiceURI}
                  onClick={(e) => e.stopPropagation()}
                  onChange={(e) => {
                    setSelectedVoiceURI(e.target.value);
                    safeStorage.set('ustozrus_voice_uri', e.target.value);
                    setUseGeminiTts(false);
                    safeStorage.set('ustozrus_use_gemini_tts', 'false');
                  }}
                  className="w-full px-3 py-2 rounded-xl border border-slate-300 bg-white text-xs font-medium text-slate-800"
                >
                  {ruVoices.map((v) => (
                    <option key={v.voiceURI} value={v.voiceURI}>
                      {v.name} ({v.lang})
                    </option>
                  ))}
                </select>
              ) : (
                <p className="text-xs text-slate-500">
                  В системе не найдены русские голоса — рекомендуем использовать Gemini Studio AI выше.
                </p>
              )}
            </div>

            <div className="flex items-center justify-between pt-2">
              <button
                type="button"
                onClick={() =>
                  speakRussian('Здравствуйте! Добро пожаловать на урок русского языка.', 0.95)
                }
                className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold"
              >
                <Volume2 className="w-4 h-4" />
                <span>{t.tutor.voiceTestBtn}</span>
              </button>

              <button
                type="button"
                onClick={() => setShowVoiceModal(false)}
                className="px-5 py-2 rounded-xl bg-indigo-900 text-white text-xs font-bold hover:bg-indigo-800"
              >
                OK
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ====================================================================
          GEMINI API KEY MODAL (PERSISTED IN LOCALSTORAGE)
      ==================================================================== */}
      {showKeyModal && (
        <div className="fixed inset-0 z-50 bg-slate-950/60 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-white rounded-3xl max-w-md w-full p-6 shadow-2xl border border-slate-200 space-y-4">
            <h3 className="text-lg font-extrabold text-slate-900 flex items-center gap-2">
              <Key className="w-5 h-5 text-indigo-900" />
              <span>{t.tutor.apiKeyModalTitle}</span>
            </h3>
            <p className="text-xs text-slate-600 leading-relaxed">
              {t.tutor.apiKeyDesc}
            </p>
            <input
              type="password"
              value={tempApiKey}
              onChange={(e) => setTempApiKey(e.target.value)}
              placeholder="AIzaSy..."
              className="w-full px-4 py-2.5 rounded-xl border border-slate-300 text-sm focus:outline-none focus:border-indigo-600"
            />
            <div className="flex items-center justify-between pt-2">
              {apiKey ? (
                <button
                  type="button"
                  onClick={() => {
                    setApiKey('');
                    setTempApiKey('');
                    safeStorage.remove('ustozrus_gemini_api_key');
                    setShowKeyModal(false);
                  }}
                  className="flex items-center gap-1 px-3 py-2 rounded-xl text-xs font-bold text-rose-600 hover:bg-rose-50"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>{t.tutor.deleteKey}</span>
                </button>
              ) : (
                <div />
              )}

              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setPendingStageForAiLesson(null);
                    setShowKeyModal(false);
                  }}
                  className="px-4 py-2 rounded-xl text-xs font-bold text-slate-600 hover:bg-slate-100"
                >
                  Отмена
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const cleanKey = tempApiKey.trim();
                    setApiKey(cleanKey);
                    safeStorage.remove('ustozrus_exhausted_models');
                    if (cleanKey) {
                      safeStorage.set('ustozrus_gemini_api_key', cleanKey);
                    } else {
                      safeStorage.remove('ustozrus_gemini_api_key');
                    }
                    const stageToRun = pendingStageForAiLesson;
                    setPendingStageForAiLesson(null);
                    setShowKeyModal(false);
                    if (cleanKey && stageToRun) {
                      handleGenerateExtraLesson(stageToRun, cleanKey);
                    }
                  }}
                  className="px-5 py-2 rounded-xl bg-indigo-900 text-white text-xs font-bold hover:bg-indigo-800"
                >
                  {t.tutor.saveKey}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
export default App;
