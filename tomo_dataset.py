import torch
import torch.utils.data as data
import pdb
import os
import os.path
import random
import numpy as np
import scipy.io as sio
from IPython.core import debugger
from case_meta_utils import compute_k_from_meta

debug = debugger.Pdb().set_trace

IMG_EXTENSIONS = ['.mat']

# --- 辅助类 ---
class JointNormalize(object):
    def __init__(self, norm=True):
        self.norm = norm

    def __call__(self, observe, geology):
        if self.norm:
            # 1. 模型数据归一化（介电常数 [0, 17] -> [0, 1]）
            Min_geo = 0.0
            Max_geo = 17.0
            geology = (geology - Min_geo) / (Max_geo - Min_geo)
            
            # 2. 观测数据归一化（E_obs -> [-1, 1]）
            Min_obs = -0.06
            Max_obs = 0.02
            observe = 2 * (observe - Min_obs) / (Max_obs - Min_obs) - 1

        return observe, geology

def is_mat_file(filename):
    filename_lower = filename.lower()
    return any(filename_lower.endswith(ext) for ext in IMG_EXTENSIONS)

def mat_loader(path):
    try:
        # 禁用完整性检查以提高速度，且防止部分非标准mat报错
        data = sio.loadmat(path, verify_compressed_data_integrity=False) 
        if not data:
             print(f"[ERROR] Loaded data is empty (file: {path})")
             return None
        return data 
    except Exception as e:
        print(f"[FATAL ERROR] Failed to load file: {path}")
        print(f"               Details: {e}")
        return None

# --- Dataset 主类 ---
class DatasetFolder(data.Dataset):
    def __init__(
        self,
        root,
        flip=True,
        norm=True,
        case_filter_file=None,
        return_case_meta=False,
        k_fill_value=np.nan,
    ):
        self.flip = flip
        self.root = root
        self.norm = norm
        self.return_case_meta = return_case_meta
        self.k_fill_value = float(k_fill_value)
        self.case_filter = self._load_case_filter(case_filter_file)
        
        # 获取文件列表
        self.obs_names = self.get_data(self.root+'/data')
        self.geo_names = self.get_con(self.obs_names)
        self.compactness_names = self.get_truth(self.obs_names)

    def _load_case_filter(self, case_filter_file):
        if not case_filter_file:
            return None
        if not os.path.exists(case_filter_file):
            raise FileNotFoundError(f"Case filter file not found: {case_filter_file}")
        with open(case_filter_file, "r", encoding="utf-8") as handle:
            case_ids = [line.strip() for line in handle if line.strip()]
        return set(case_ids)

    def _extract_case_id(self, path):
        parts = os.path.normpath(path).split(os.sep)
        for part in parts:
            if "case_" in part:
                return part
        return ""

    def _load_sample(self, observe_path, geology_path, compactness_path):
        while True:
            data_model = mat_loader(geology_path)
            data_obs = mat_loader(observe_path)
            data_compactness = mat_loader(compactness_path)

            if data_model is not None and data_obs is not None and data_compactness is not None:
                break

            raise RuntimeError(
                "Failed to load paired sample files: observe='{}', model='{}', truth='{}'".format(
                    observe_path,
                    geology_path,
                    compactness_path,
                )
            )

        geology_raw = data_model['model1']
        observe = data_obs['E_obs']

        if 'model3' in data_compactness:
            compactness_truth_raw = data_compactness['model3']
        else:
            print(f"[FATAL] Cannot find 'model3' key in {compactness_path}. Using placeholder.")
            compactness_truth_raw = np.zeros_like(geology_raw)

        meta = data_obs.get('meta')
        case_id = self._extract_case_id(observe_path)
        k_true = self.k_fill_value
        if meta is not None:
            try:
                meta_struct = meta[0, 0]
                meta_dict = {}
                for field in meta_struct.dtype.names:
                    arr = np.array(meta_struct[field])
                    meta_dict[field] = arr.squeeze().item() if arr.size == 1 else arr
                k_true = float(compute_k_from_meta(meta_dict))
                if not case_id and 'case_id' in meta_dict:
                    case_id = f"case_{int(meta_dict['case_id']):05d}"
            except Exception as exc:
                print(f"[WARN] Failed to compute K_true from meta ({observe_path}): {exc}")

        observe = torch.from_numpy(observe).float()
        if observe.shape[0] == 1200 and observe.shape[1] == 99:
            observe = observe.transpose(0, 1)
        elif observe.shape[0] == 99 and observe.shape[1] == 1200:
            pass
        else:
            raise ValueError(f"Unexpected E_obs shape: {observe.shape}")
        observe = observe.unsqueeze(0)

        # model1 keeps MATLAB row 11:100 and column 12:110. The raw scipy array
        # is not transposed here, so MATLAB columns 12:110 are Python [11:110].
        geology = torch.from_numpy(geology_raw)[10:-10, 11:110].unsqueeze(0).float()
        compactness_truth = torch.from_numpy(compactness_truth_raw)[10:-10, 11:110].unsqueeze(0).float()

        if observe.shape[1] != geology.shape[2]:
            raise ValueError(
                "E_obs A-scan count must match model1 label columns: "
                f"observe_path='{observe_path}', geology_path='{geology_path}', "
                f"E_obs shape={tuple(observe.shape)}, label shape={tuple(geology.shape)}"
            )

        if self.flip and torch.rand(1) < 0.5:
            geology = geology.flip(2)
            compactness_truth = compactness_truth.flip(2)
            observe = observe.flip(1)

        norm_op = JointNormalize(self.norm)
        observe, geology = norm_op(observe, geology)

        compactness_truth = torch.clamp(compactness_truth, min=0.0)
        compactness_truth = compactness_truth / 100.0

        return {
            "observe": observe,
            "geology": geology,
            "observe_path": observe_path,
            "geology_path": geology_path,
            "compactness_truth": compactness_truth,
            "k_true": float(k_true),
            "case_id": case_id,
        }

    def get_data(self, path):
        data_list = []
        if os.path.isdir(path):
            data = [os.path.join(path, d) for d in os.listdir(path) if is_mat_file(d)]
            data_list += data
        
        # 兼容子目录结构
        groups = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
        for i in sorted(groups):
            if self.case_filter is not None and i not in self.case_filter:
                continue
            group_path = os.path.join(path, i)
            data = [os.path.join(group_path, d) for d in os.listdir(group_path) if is_mat_file(d)]
            data_list += data
        return data_list

    def get_con(self, data_list):
        corrected_list = [i.replace("my_tomo_model", "my_tomo_data") for i in data_list]
        con_list = [i.replace("/data/", "/model/") for i in corrected_list]
        return con_list 

    def get_truth(self, data_list):
        truth_list = [i.replace("/data/", "/truth1/") for i in data_list]
        return truth_list
    
    def __getitem__(self, index):
        while True:
            observe_path = self.obs_names[index]
            geology_path = self.geo_names[index]
            compactness_path = self.compactness_names[index]
            try:
                sample = self._load_sample(observe_path, geology_path, compactness_path)
                break
            except RuntimeError:
                index = (index + 1) % len(self.obs_names)
                print(f"[WARN] Load failed, trying next index: {index}")

        if self.return_case_meta:
            k_true_tensor = torch.tensor([sample["k_true"]], dtype=torch.float32)
            return (
                sample["observe"],
                sample["geology"],
                sample["observe_path"],
                sample["geology_path"],
                sample["compactness_truth"],
                k_true_tensor,
                sample["case_id"],
            )

        return (
            sample["observe"],
            sample["geology"],
            sample["observe_path"],
            sample["geology_path"],
            sample["compactness_truth"],
        )

    def __len__(self):
        return len(self.geo_names)


class CaseDatasetFolder(DatasetFolder):
    def __init__(
        self,
        root,
        case_num_samples=8,
        flip=True,
        norm=True,
        case_filter_file=None,
        return_case_meta=True,
        k_fill_value=np.nan,
    ):
        super().__init__(
            root=root,
            flip=flip,
            norm=norm,
            case_filter_file=case_filter_file,
            return_case_meta=return_case_meta,
            k_fill_value=k_fill_value,
        )
        self.case_num_samples = int(case_num_samples)
        if self.case_num_samples <= 0:
            raise ValueError("case_num_samples must be positive, got {}".format(case_num_samples))
        self.case_to_samples = self._build_case_index()
        self.case_ids = sorted(self.case_to_samples.keys())

    def _build_case_index(self):
        case_to_samples = {}
        for observe_path, geology_path, compactness_path in zip(
            self.obs_names,
            self.geo_names,
            self.compactness_names,
        ):
            case_id = self._extract_case_id(observe_path)
            if not case_id:
                case_id = os.path.basename(os.path.dirname(observe_path))
            case_to_samples.setdefault(case_id, []).append(
                (observe_path, geology_path, compactness_path)
            )
        for case_id in case_to_samples:
            case_to_samples[case_id] = sorted(case_to_samples[case_id], key=lambda item: item[0])
        return case_to_samples

    def _select_case_samples(self, case_samples):
        if len(case_samples) >= self.case_num_samples:
            if self.flip:
                selected = random.sample(case_samples, self.case_num_samples)
            else:
                selected = list(case_samples[:self.case_num_samples])
        else:
            selected = list(case_samples)
            extra = random.choices(case_samples, k=self.case_num_samples - len(case_samples))
            selected.extend(extra)
        return selected

    def __getitem__(self, index):
        case_id = self.case_ids[index]
        case_samples = self._select_case_samples(self.case_to_samples[case_id])
        loaded_samples = [
            self._load_sample(observe_path, geology_path, compactness_path)
            for observe_path, geology_path, compactness_path in case_samples
        ]

        observe = torch.stack([sample["observe"] for sample in loaded_samples], dim=0)
        geology = torch.stack([sample["geology"] for sample in loaded_samples], dim=0)
        compactness_truth = torch.stack(
            [sample["compactness_truth"] for sample in loaded_samples],
            dim=0,
        )
        k_true_values = [sample["k_true"] for sample in loaded_samples]
        finite_k_values = [value for value in k_true_values if np.isfinite(value)]
        k_true_case = float(np.mean(finite_k_values)) if finite_k_values else self.k_fill_value
        observe_paths = [sample["observe_path"] for sample in loaded_samples]
        geology_paths = [sample["geology_path"] for sample in loaded_samples]
        sample_ids = [os.path.splitext(os.path.basename(path))[0] for path in observe_paths]

        if self.return_case_meta:
            return (
                observe,
                geology,
                observe_paths,
                geology_paths,
                compactness_truth,
                torch.tensor([k_true_case], dtype=torch.float32),
                case_id,
                sample_ids,
            )

        return observe, geology, observe_paths, geology_paths, compactness_truth

    def __len__(self):
        return len(self.case_ids)
