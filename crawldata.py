import requests
import pandas as pd
import time
from datetime import datetime

class DNSEDataFetcher:
    def __init__(self, symbol, interval, start_date, end_date):
        self.symbol = symbol
        self.interval = interval
        self.start_date = start_date
        self.end_date = end_date
        
        # Endpoint Chart API công khai của DNSE (Entrade) dành cho Phái sinh
        self.base_url = "https://services.entrade.com.vn/chart-api/v2/ohlcs/derivative"

    def _date_to_timestamp(self, date_str):
        # Chuyển đổi ngày (DD/MM/YYYY) sang Unix Timestamp (giây)
        dt = datetime.strptime(date_str, "%d/%m/%Y")
        return int(dt.timestamp())

    def fetch(self) -> pd.DataFrame:
        print(f"[*] Đang kết nối tới máy chủ DNSE để tải dữ liệu {self.symbol}...")
        
        start_ts = self._date_to_timestamp(self.start_date)
        end_ts = self._date_to_timestamp(self.end_date)
        
        all_data = {
            't': [], 'o': [], 'h': [], 'l': [], 'c': [], 'v': []
        }
        
        current_from = start_ts
        
        # Vòng lặp tải dữ liệu (API thường giới hạn số nến mỗi lần gọi, nên cần lặp)
        while current_from < end_ts:
            params = {
                'symbol': self.symbol,
                'resolution': self.interval,
                'from': current_from,
                'to': end_ts
            }
            
            try:
                response = requests.get(self.base_url, params=params, timeout=10)
                
                if response.status_code != 200:
                    print(f"[!] Lỗi kết nối: HTTP {response.status_code}")
                    break
                    
                data = response.json()
                
                # Trạng thái API trả về không có dữ liệu
                if 's' in data and data['s'] == 'no_data':
                    break
                    
                # Ghép dữ liệu mới vào mảng tổng
                all_data['t'].extend(data['t'])
                all_data['o'].extend(data['o'])
                all_data['h'].extend(data['h'])
                all_data['l'].extend(data['l'])
                all_data['c'].extend(data['c'])
                all_data['v'].extend(data['v'])
                
                # Cập nhật mốc thời gian cho vòng lặp tiếp theo (+1 giây để không bị trùng nến)
                current_from = data['t'][-1] + 1
                
                # Tránh Spam API
                time.sleep(0.1)
                
            except Exception as e:
                print(f"[!] Lỗi trong quá trình tải: {e}")
                break

        # Nếu mảng rỗng
        if not all_data['t']:
            print("[!] Không tìm thấy dữ liệu trong khoảng thời gian này.")
            return pd.DataFrame()

        # Chuyển đổi sang Pandas DataFrame
        df = pd.DataFrame({
            'timestamp': all_data['t'],
            'Open': all_data['o'],
            'High': all_data['h'],
            'Low': all_data['l'],
            'Close': all_data['c'],
            'Volume': all_data['v']
        })

        # Xử lý thời gian: Đổi từ Timestamp sang Datetime và cộng 7 tiếng (Múi giờ VN UTC+7)
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s') + pd.Timedelta(hours=7)
        df.set_index('timestamp', inplace=True)
        
        # Lọc bỏ các nến ngoài giờ giao dịch (Chỉ giữ từ 08:45 đến 14:45)
        # Phái sinh VN mở ATO lúc 8:45 và đóng ATC lúc 14:45
        df = df[(df.index.time >= pd.to_datetime('08:45').time()) & 
                (df.index.time <= pd.to_datetime('14:45').time())]

        return df.astype(float)


if __name__ == "__main__":
    # ================= CẤU HÌNH =================
    SYMBOL = "VN30F1M"
    INTERVAL = "5"         # Khung 5 phút
    START_DATE = "01/01/2023"
    END_DATE = "01/01/2026"
    # ============================================
    
    crawler = DNSEDataFetcher(SYMBOL, INTERVAL, START_DATE, END_DATE)
    df_data = crawler.fetch()
    
    if not df_data.empty:
        csv_filename = f"{SYMBOL}_{INTERVAL}m_data.csv"
        df_data.to_csv(csv_filename)
        print(f"[✓] THÀNH CÔNG! Đã lưu dữ liệu vào: {csv_filename}")
        print(f"[i] Tổng cộng: {len(df_data)} nến 5 phút hợp lệ.")
        print("-" * 50)
        print("Mẫu dữ liệu 5 dòng đầu tiên:")
        print(df_data.head())