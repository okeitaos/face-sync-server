import "dotenv/config";
import express from "express";
import cors from "cors";
import { createClient } from "@supabase/supabase-js";
import * as faceapi from "@vladmandic/face-api";
import { Canvas, Image, ImageData } from "canvas";

/* ================= FACE-API SETUP ================= */
faceapi.env.monkeyPatch({ Canvas, Image, ImageData });

/* ================= APP ================= */
const app = express();
app.use(express.json({ limit: "10mb" }));

/* ================= CORS ================= */
/*
  ✅ ใช้แบบนี้พอแล้ว
  ❌ ห้ามใช้ app.options("*")
*/
app.use(
  cors({
    origin: "*", // production แนะนำ lock เป็นโดเมนจริง
    methods: ["GET", "POST", "OPTIONS"],
    allowedHeaders: ["Content-Type", "Authorization"],
  })
);

/* ================= ENV ================= */
const PORT = process.env.PORT || 3000;
const SUPABASE_URL = process.env.SUPABASE_URL;
const SUPABASE_SERVICE_ROLE_KEY = process.env.SUPABASE_SERVICE_ROLE_KEY;

if (!SUPABASE_URL || !SUPABASE_SERVICE_ROLE_KEY) {
  console.error("❌ Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY");
  process.exit(1);
}

/* ================= SUPABASE ================= */
const supabase = createClient(
  SUPABASE_URL,
  SUPABASE_SERVICE_ROLE_KEY
);

/* ================= FACE MODELS ================= */
let modelsLoaded = false;

async function loadModels() {
  if (modelsLoaded) return;

  const MODEL_URL =
    "https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/";

  await faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_URL);
  await faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL);
  await faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL);

  modelsLoaded = true;
  console.log("✅ Face models loaded");
}

/* ================= QUALITY ================= */
function calcQuality(face) {
  const box = face.detection.box;
  return (
    (Math.min(box.width, box.height) / 280) *
    face.detection.score
  );
}

/* ================= SYNC API ================= */
app.post("/sync", async (req, res) => {
  try {
    await loadModels();

    const BATCH_SIZE = 10;

    const { data: files, error } = await supabase
      .from("file_hashes")
      .select("*")
      .eq("synced", false)
      .limit(BATCH_SIZE);

    if (error) throw error;

    if (!files || files.length === 0) {
      return res.json({
        status: "ok",
        message: "No pending images",
      });
    }

    let synced = 0;
    let skipped = 0;

    for (const file of files) {
      try {
        /* ---------- download image ---------- */
        const { data: imgData, error: dlErr } =
          await supabase.storage
            .from("gallery")
            .download(file.file_path);

        if (dlErr || !imgData) {
          skipped++;
          continue;
        }

        const buffer = Buffer.from(
          await imgData.arrayBuffer()
        );

        const img = await faceapi.bufferToImage(buffer);

        /* ---------- detect faces ---------- */
        const faces = await faceapi
          .detectAllFaces(img)
          .withFaceLandmarks()
          .withFaceDescriptors();

        // ต้องมีหน้าเดียว
        if (faces.length !== 1) {
          skipped++;
          continue;
        }

        const quality = calcQuality(faces[0]);
        if (quality < 0.45) {
          skipped++;
          continue;
        }

        /* ---------- insert face vector ---------- */
        await supabase.from("face_index").insert({
          image_id: file.id,
          photographer_code: file.user_id,
          face_vector: Array.from(faces[0].descriptor),
          quality_score: quality,
        });

        /* ---------- mark synced ---------- */
        await supabase
          .from("file_hashes")
          .update({ synced: true })
          .eq("id", file.id);

        synced++;
      } catch (e) {
        console.error("SYNC ERROR:", e.message);
        skipped++;
      }
    }

    return res.json({
      status: "done",
      synced,
      skipped,
    });
  } catch (err) {
    console.error("SERVER ERROR:", err);
    return res.status(500).json({
      status: "error",
      message: err.message,
    });
  }
});

/* ================= HEALTH CHECK ================= */
app.get("/", (req, res) => {
  res.send("🚀 Face Sync Server is running");
});

/* ================= START ================= */
app.listen(PORT, () => {
  console.log(`🚀 Face Sync Server running on port ${PORT}`);
});
