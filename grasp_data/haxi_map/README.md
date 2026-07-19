# haxi_map

`haxi_company_name_scraper.py` 用于从 `haxi_map.xlsx` 中读取公司 ID，并在 FactSet company-security 页面逐个提取页面顶部公司名称。

运行：

```bash
python grasp_data/haxi_map/haxi_company_name_scraper.py
```

输入：

```text
grasp_data/haxi_map/haxi_map.xlsx
```

输出：

```text
grasp_data/haxi_map/output/haxi_id_company_name_mapping.csv
grasp_data/haxi_map/output/haxi_id_company_name_failed.csv
```

核心提取 selector：

```css
div.tfv-app-header div.tfv-app-header-primary span.tfv-infobox-link.ks-infobox-target
```
