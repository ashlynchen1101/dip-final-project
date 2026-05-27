import streamlit as st
import cv2
import numpy as np
import qrcode
from io import BytesIO

# 設定網頁標題與選單
st.set_page_config(page_title="影像處理期末專題", layout="wide")

# --- 側邊欄：導覽與 QR Code ---
st.sidebar.title("📌 專題導覽")
selection = st.sidebar.radio("請選擇展示項目：", ["指定題目：傅立葉互動工具", "自選題目：影像修復應用"])

# 檔案上傳器
uploaded_file = st.sidebar.file_uploader("上傳測試照片", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # 讀取影像並轉為灰階
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 0)
    rows, cols = img.shape
    crow, ccol = rows//2, cols//2

    # 進行傅立葉轉換
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)

    # --- 頁面 1：指定題目 ---
    if selection == "指定題目：傅立葉互動工具":
        st.title("題目：二維傅立葉轉換實驗室")
        st.write("透過調整濾波器半徑，觀察影像在頻域過濾後的變化。")
        
        r = st.slider("調整半徑 (Radius)", 1, 200, 75)

        # 遮罩製作
        mask_low = np.zeros((rows, cols), np.uint8)
        cv2.circle(mask_low, (ccol, crow), r, 1, -1)
        mask_high = np.ones((rows, cols), np.uint8)
        cv2.circle(mask_high, (ccol, crow), r, 0, -1)

        # 逆轉換
        img_low = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * mask_low)))
        img_high = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * mask_high)))

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("原始影像")
            st.image(img, width="stretch")
            st.subheader("低通濾波 (平滑/模糊)")
            st.image(np.uint8(np.clip(img_low, 0, 255)), width="stretch")
        with col2:
            st.subheader("功率譜 (Power Spectrum)")
            st.image(magnitude_spectrum / np.max(magnitude_spectrum), width="stretch")
            st.subheader("高通濾波 (邊緣提取)")
            st.image(np.uint8(np.clip(img_high, 0, 255)), width="stretch")

    # --- 頁面 2：自選題目 ---
    else:
        st.title("🛠️ 自選題目：影像去噪與修復應用")
        st.write("利用低通濾波器去除影像中的高頻雜訊（如雪花紋），恢復影像品質。")

        repair_r = st.slider("修復強度調整 (濾除高頻之半徑)", 10, 150, 60)
        
        # 修復遮罩
        r_mask = np.zeros((rows, cols), np.uint8)
        cv2.circle(r_mask, (ccol, crow), repair_r, 1, -1)
        img_repaired = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * r_mask)))

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("🚨 待修復影像 (含雜訊)")
            st.image(img, width="stretch", caption="原始受損影像")
        with c2:
            st.subheader("✅ 修復後影像")
            st.image(np.uint8(np.clip(img_repaired, 0, 255)), width="stretch", caption="去噪修復結果")
        
        st.divider()
        st.markdown("### 📝 修復原理說明")
        st.info("雜訊通常存在於影像的高頻部分。透過低通濾波器將這些高頻成分濾除，可以有效地平滑掉噪點，達到影像修復的效果。")

else:
    st.title("處理期末專題")
    st.warning("請在左側邊欄上傳照片以開始 Demo。")

