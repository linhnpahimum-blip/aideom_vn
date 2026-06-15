"""Module data_loader phục vụ việc nạp, tiền xử lý và kiểm định dữ liệu vĩ mô,

ngành và vùng của Việt Nam trong hệ thống hỗ trợ ra quyết định AIDEOM-VN.

Author: Nguyen Phuong Linh
Year: 2026
"""

import logging
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

# =====================================================================
# CẤU HÌNH LOGGING CHUẨN HOÁ
# =====================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("AIDEOM_VN.DataLoader")


class DataValidationError(Exception):
    """Ngoại lệ tùy chỉnh phục vụ cho việc phát hiện các lỗi nghiêm trọng

    liên quan đến cấu trúc hoặc phân tích dữ liệu đầu vào vĩ mô/ngành/vùng.
    """

    pass


class DataLoader:
    """Lớp chuyên sâu xử lý pipeline dữ liệu (E-T-L đơn giản) cho đồ án.

    Bao gồm việc đọc file CSV, kiểm tra cấu trúc cột, phát hiện dữ liệu thiếu
    (missing values), phân tích giá trị dị biệt (outliers) bằng IQR/Z-score.
    """

    def __init__(self, data_dir: str = "data"):
        """Khởi tạo DataLoader với đường dẫn thư mục chứa dữ liệu thô.

        Args:
            data_dir (str): Đường dẫn đến thư mục chứa các file dữ liệu CSV.
                            Mặc định là 'data'.
        """
        self.data_dir = data_dir
        logger.info(
            f"Khởi tạo DataLoader thành công. Thư mục dữ liệu cấu hình: {data_dir}"
        )

        # Định nghĩa cấu trúc cột bắt buộc để validate dữ liệu đầu vào
        self.required_columns: Dict[str, List[str]] = {
            "macro": [
                "year",
                "GDP_trillion_VND",
                "GDP_growth_pct",
                "digital_economy_share_GDP_pct",
            ],
            "sectors": [
                "sector_id",
                "sector_name_en",
                "gdp_share_2024_pct",
                "growth_rate_2024_pct",
                "digital_index_0_100",
                "ai_readiness_0_100",
                "automation_risk_pct",
            ],
            "regions": [
                "region_id",
                "region_name_en",
                "grdp_trillion_VND",
                "digital_index_0_100",
                "ai_readiness_0_100",
                "gini_coef",
            ],
        }

    def _get_file_path(self, file_name: str) -> str:
        """Hàm nội bộ tìm đường dẫn file tuyệt đối hoặc tương đối chính xác.

        Hỗ trợ tìm kiếm thông minh nếu tên file không chứa hậu tố mở rộng.

        Args:
            file_name (str): Tên file cần lấy đường dẫn (ví dụ:
              'vietnam_macro_2020_2025').

        Returns:
            str: Đường dẫn hoàn chỉnh của file.

        Raises:
            FileNotFoundError: Nếu file dữ liệu không tồn tại trong thư mục.
        """
        base_path = os.path.join(self.data_dir, file_name)
        if os.path.exists(base_path):
            return base_path
        if os.path.exists(f"{base_path}.csv"):
            return f"{base_path}.csv"

        # Tìm kiếm fuzzy trong thư mục nếu có chứa pattern tên file
        for file in os.listdir(self.data_dir):
            if file.startswith(file_name):
                return os.path.join(self.data_dir, file)

        error_msg = f"Không tìm thấy file dữ liệu bắt đầu bằng '{file_name}' tại {self.data_dir}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)

    def validate_dataframe(self, df: pd.DataFrame, file_type: str) -> bool:
        """Kiểm tra tính hợp lệ về mặt cấu trúc bảng dữ liệu DataFrame.

        Đảm bảo các cột cốt lõi phục vụ thuật toán tối ưu và dự báo phải tồn tại.

        Args:
            df (pd.DataFrame): DataFrame dữ liệu cần kiểm tra.
            file_type (str): Thể loại file để đối chiếu mẫu ('macro',
              'sectors', 'regions').

        Returns:
            bool: Trả về True nếu DataFrame vượt qua bài kiểm tra cấu trúc.

        Raises:
            DataValidationError: Nếu thiếu cột bắt buộc.
        """
        if file_type not in self.required_columns:
            logger.warning(
                f"Thể loại file '{file_type}' chưa được định nghĩa tập cột mẫu bắt buộc."
            )
            return True

        expected_cols = self.required_columns[file_type]
        missing_cols = [col for col in expected_cols if col not in df.columns]

        if missing_cols:
            msg = f"Lỗi cấu trúc file {file_type}: Thiếu các cột bắt buộc: {missing_cols}"
            logger.critical(msg)
            raise DataValidationError(msg)

        logger.info(
            f"Xác thực cấu trúc file '{file_type}' thành công. Toàn bộ {len(expected_cols)} cột lõi đều hợp lệ."
        )
        return True

    def check_missing_values(
        self, df: pd.DataFrame, strategy: str = "impute_mean"
    ) -> pd.DataFrame:
        """Kiểm tra và xử lý các giá trị bị khuyết thiếu (NaN/Null) trong bảng.

        Đảm bảo chuỗi số liệu sạch trước khi chuyển giao sang mô hình toán học.

        Args:
            df (pd.DataFrame): DataFrame dữ liệu cần rà soát khuyết thiếu.
            strategy (str): Chiến lược xử lý. Các lựa chọn: 'raise_error',
              'drop', 'impute_mean'. Mặc định điền bằng giá trị trung bình cột
              ('impute_mean').

        Returns:
            pd.DataFrame: DataFrame đã được xử lý làm sạch phần khuyết thiếu.

        Raises:
            DataValidationError: Nếu phát hiện dữ liệu trống và cấu hình là
              'raise_error'.
        """
        df_cleaned = df.copy()
        null_counts = df_cleaned.isnull().sum()
        total_missing = null_counts.sum()

        if total_missing == 0:
            logger.info("Rà soát dữ liệu khuyết thiếu: Bảng dữ liệu hoàn toàn sạch (0 missing values).")
            return df_cleaned

        logger.warning(
            f"Phát hiện tổng cộng {total_missing} ô dữ liệu bị trống trong bảng dữ liệu."
        )
        for col, missing_num in null_counts.items():
            if missing_num > 0:
                logger.warning(
                    f"-> Cột '{col}' đang thiếu {missing_num} bản ghi số liệu."
                )

        if strategy == "raise_error":
            raise DataValidationError(
                f"Hệ thống dừng hoạt động do cấu hình nghiêm ngặt phát hiện missing values ({total_missing} ô trống)."
            )
        elif strategy == "drop":
            df_cleaned = df_cleaned.dropna()
            logger.info(
                f"Đã loại bỏ các dòng chứa giá trị trống. Quy mô bảng giảm xuống còn {len(df_cleaned)} dòng."
            )
        elif strategy == "impute_mean":
            for col in df_cleaned.columns:
                if (
                    df_cleaned[col].dtype in [np.float64, np.int64]
                    and df_cleaned[col].isnull().any()
                ):
                    mean_val = df_cleaned[col].mean()
                    df_cleaned[col] = df_cleaned[col].fillna(mean_val)
                    logger.info(
                        f"Đã tự động bù đắp (impute) giá trị trống cột '{col}' bằng giá trị trung bình: {mean_val:.2f}"
                    )

        return df_cleaned

    def detect_outliers_iqr(
        self, df: pd.DataFrame, columns: List[str], threshold: float = 1.5
    ) -> Dict[str, List[Tuple[int, float]]]:
        """Phát hiện các giá trị dị biệt (outliers) dựa trên phương pháp

        Khoảng biến thiên tứ phân vị (Interquartile Range - IQR). Phương pháp này
        phù hợp cho các bộ dữ liệu nhỏ, phi tuyến tính.

        Args:
            df (pd.DataFrame): DataFrame cần phân tích outliers.
            columns (List[str]): Danh sách các tên cột dạng số cần kiểm tra.
            threshold (float): Hệ số nhân khoảng IQR (thường dùng 1.5 hoặc
              3.0). Mặc định là 1.5.

        Returns:
            Dict[str, List[Tuple[int, float]]]: Từ điển lưu thông tin outliers
            theo cấu trúc {tên_cột: [(chỉ_số_dòng, giá_tri_dị_biệt), ...]}.
        """
        outliers_report: Dict[str, List[Tuple[int, float]]] = {}

        for col in columns:
            if col not in df.columns:
                continue
            if not np.issubdtype(df[col].dtype, np.number):
                continue

            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1

            lower_bound = q1 - threshold * iqr
            upper_bound = q3 + threshold * iqr

            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]

            if not outliers.empty:
                outliers_report[col] = list(zip(outliers.index, outliers[col]))
                logger.warning(
                    f"Phát hiện {len(outliers)} outliers tại cột '{col}' qua thuật toán IQR "
                    f"(Ngưỡng dưới: {lower_bound:.2f}, Ngưỡng trên: {upper_bound:.2f})"
                )
                for idx, val in outliers_report[col]:
                    logger.debug(
                        f"   -> Dòng index {idx}: Giá trị dị biệt = {val}"
                    )

        if not outliers_report:
            logger.info("Thuật toán IQR xác nhận bộ dữ liệu không chứa outliers mang tính cực đoan.")

        return outliers_report

    def _load_generic_csv(self, file_name: str, file_type: str) -> pd.DataFrame:
        """Hàm dùng chung đóng vai trò engine cốt lõi để đọc, kiểm tra lỗi và

        bắt lỗi chi tiết khi xử lý file CSV.

        Args:
            file_name (str): Tên của tệp CSV (có hoặc không có đuôi mở rộng).
            file_type (str): Phân loại dữ liệu ('macro', 'sectors', 'regions')
                             phục vụ tầng xác thực.

        Returns:
            pd.DataFrame: DataFrame dữ liệu chuẩn đã qua xử lý lọc sạch lỗi.

        Raises:
            DataValidationError: Nếu có lỗi logic dữ liệu.
            Exception: Lỗi hệ thống hoặc lỗi phân tích cú pháp pandas.
        """
        try:
            full_path = self._get_file_path(file_name)
            logger.info(f"Bắt đầu pipeline nạp tệp tin: {full_path}")

            # Đọc file CSV bằng pandas engine tốt nhất, loại bỏ khoảng trắng thừa ở header
            df = pd.read_csv(full_path, sep=None, engine="python")
            df.columns = df.columns.str.strip()

            # Bước 1: Kiểm thử cấu trúc cột bắt buộc
            self.validate_dataframe(df, file_type)

            # Bước 2: Kiểm tra xử lý giá trị trống
            df = self.check_missing_values(df, strategy="impute_mean")

            # Bước 3: Rà soát nhanh các chỉ số số học để log cảnh báo outliers
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            # Bỏ các cột ID hoặc mốc thời gian ra khỏi danh sách check dị biệt
            exclude_keywords = ["id", "year"]
            cols_to_check = [
                c
                for col in numeric_cols
                if not any(k in (c := col.lower()) for k in exclude_keywords)
            ]
            self.detect_outliers_iqr(df, cols_to_check)

            logger.info(
                f"Pipeline xử lý hoàn tất cho file {file_name}. Tổng số bản ghi nạp: {len(df)}"
            )
            return df

        except FileNotFoundError as fnf_error:
            logger.error(
                f"Lỗi hệ thống tập tin: Không tìm thấy file {file_name}. Chi tiết: {str(fnf_error)}"
            )
            raise
        except pd.errors.ParserError as parse_error:
            logger.critical(
                f"Lỗi cú pháp nội dung file CSV {file_name}: Định dạng lỗi cấu trúc dữ liệu. "
                f"Chi tiết: {str(parse_error)}"
            )
            raise DataValidationError(f"Thất bại khi parse CSV: {str(parse_error)}")
        except Exception as general_error:
            logger.critical(
                f"Lỗi không xác định phát sinh trong quá trình vận hành DataLoader cho file {file_name}. "
                f"Chi tiết: {str(general_error)}",
                exc_info=True,
            )
            raise

    def load_macro(self, file_name: str = "vietnam_macro_2020_2025") -> pd.DataFrame:
        """Nạp dữ liệu kinh tế vĩ mô Việt Nam phục vụ cho Module M1 (Dự báo GDP

        và ước lượng chỉ số TFP theo Cobb-Douglas).

        Args:
            file_name (str): Tên file vĩ mô trong thư mục data. Mặc định là
              'vietnam_macro_2020_2025'.

        Returns:
            pd.DataFrame: DataFrame vĩ mô sạch chuẩn.
        """
        logger.info("Yêu cầu nạp dữ liệu Kinh tế Vĩ mô (Macro Data)...")
        return self._load_generic_csv(file_name, "macro")

    def load_sectors(self, file_name: str = "vietnam_sectors_2024") -> pd.DataFrame:
        """Nạp dữ liệu chi tiết của 10 ngành kinh tế Việt Nam phục vụ Module M2

        (Tính chỉ số xếp hạng ưu tiên Priority) và M4 (Tính NetJob dịch chuyển lao
        động).

        Args:
            file_name (str): Tên file dữ liệu ngành. Mặc định là
              'vietnam_sectors_2024'.

        Returns:
            pd.DataFrame: DataFrame ngành sạch chuẩn.
        """
        logger.info("Yêu cầu nạp dữ liệu Các ngành kinh tế (Sectors Data)...")
        return self._load_generic_csv(file_name, "sectors")

    def load_regions(self, file_name: str = "vietnam_regions_2024") -> pd.DataFrame:
        """Nạp dữ liệu 6 vùng kinh tế - xã hội phục vụ Module M2 (Xếp hạng

        TOPSIS) và Module M3 (Mô hình quy hoạch tuyến tính tối ưu hoá tài khoá số
        có ràng buộc công bằng vùng miền C5).

        Args:
            file_name (str): Tên file dữ liệu vùng. Mặc định là
              'vietnam_regions_2024'.

        Returns:
            pd.DataFrame: DataFrame vùng sạch chuẩn.
        """
        logger.info("Yêu cầu nạp dữ liệu 6 Vùng kinh tế - xã hội (Regions Data)...")
        return self._load_generic_csv(file_name, "regions")


# =====================================================================
# KHỐI KHỞI CHẠY KIỂM THỬ (UNIT TEST / SIMULATION) KHI CHẠY TRỰC TIẾP FILE
# =====================================================================
if __name__ == "__main__":
    logger.info("=== BẮT ĐẦU CHẠY KIỂM THỬ MODULE DATA_LOADER THỦ CÔNG ===")

    # Giả lập tạo thư mục và sinh dữ liệu test giả lập nếu chưa có file thực tế
    os.makedirs("data", exist_ok=True)

    # 1. Tạo file giả lập macro
    if not os.path.exists("data/vietnam_macro_2020_2025.csv"):
        macro_mock = pd.DataFrame(
            {
                "year": [2020, 2021, 2022, 2023, 2024, 2025],
                "GDP_trillion_VND": [
                    8044.4,
                    8487.5,
                    9513.3,
                    10221.8,
                    11511.9,
                    12847.6,
                ],
                "GDP_growth_pct": [2.91, 2.58, 8.02, 5.05, 7.09, 8.02],
                "digital_economy_share_GDP_pct": [
                    12.0,
                    12.7,
                    14.3,
                    16.5,
                    18.3,
                    19.5,
                ],
            }
        )
        macro_mock.to_csv("data/vietnam_macro_2020_2025.csv", index=False)
        logger.info("Đã khởi tạo file dữ liệu giả lập macro_mock để test file.")

    # Khởi chạy DataLoader thực tế
    try:
        loader = DataLoader(data_dir="data")
        df_macro = loader.load_macro()
        print("\n--- KẾT QUẢ IN THỬ DỮ LIỆU VĨ MÔ ĐÃ ĐƯỢC LÀM SẠCH ---")
        print(df_macro.head())

        # Thử nghiệm bắt lỗi giả lập
        logger.info("Thử nghiệm validate một DataFrame lỗi cấu trúc (thiếu cột)...")
        bad_df = pd.DataFrame({"dummy_column": [1, 2, 3]})
        try:
            loader.validate_dataframe(bad_df, "macro")
        except DataValidationError as e:
            logger.info(
                f"Kiểm thử bắt lỗi cấu trúc thành công! Đã bắt được lỗi ngoại lệ dự kiến: {e}"
            )

    except Exception as ex:
        logger.error(f"Quá trình test thủ công module phát sinh lỗi: {ex}")

    logger.info("=== KẾT THÚC QUY TRÌNH CHẠY THỬ MODULE DATA_LOADER ===")