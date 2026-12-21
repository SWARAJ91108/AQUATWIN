USE aquatwin;

CREATE TABLE users (
  user_id INT AUTO_INCREMENT PRIMARY KEY,
  name VARCHAR(120) NOT NULL,
  email VARCHAR(255) NOT NULL UNIQUE,
  phone VARCHAR(30) NOT NULL,
  organization_name VARCHAR(180) NULL,
  password_hash VARCHAR(255) NOT NULL,
  role ENUM('operator', 'manager', 'sustainability', 'student', 'researcher') NOT NULL,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE facilities (
  facility_id INT AUTO_INCREMENT PRIMARY KEY,
  user_id INT NOT NULL,
  organization_name VARCHAR(180) NOT NULL,
  facility_name VARCHAR(180) NOT NULL,
  facility_type VARCHAR(100) NOT NULL,
  location VARCHAR(180) NOT NULL,
  sampling_points TEXT NULL,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

SHOW TABLES;





USE aquatwin;

CREATE TABLE samples (
  sample_id INT AUTO_INCREMENT PRIMARY KEY,
  facility_id INT NOT NULL,
  sample_code VARCHAR(80) NOT NULL,
  sample_date DATE NOT NULL,
  sampling_point VARCHAR(140) NOT NULL,
  sample_stage ENUM('raw', 'intermediate', 'post_treatment') NOT NULL DEFAULT 'raw',
  source VARCHAR(180) NOT NULL DEFAULT 'Manual entry',
  flow_volume_m3 DOUBLE NULL,
  status ENUM('valid', 'needs_review', 'archived') NOT NULL DEFAULT 'valid',
  notes TEXT NULL,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (facility_id) REFERENCES facilities(facility_id) ON DELETE CASCADE
);

SHOW TABLES;







USE aquatwin;

CREATE TABLE treatment_scenarios (
  scenario_id INT AUTO_INCREMENT PRIMARY KEY,
  facility_id INT NOT NULL,
  scenario_name VARCHAR(160) NOT NULL,
  process_stages JSON NOT NULL,
  assumptions_version VARCHAR(64) NOT NULL DEFAULT 'v1.0-pending',
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (facility_id) REFERENCES facilities(facility_id) ON DELETE CASCADE
);

SHOW TABLES;



USE aquatwin;

CREATE TABLE scenario_results (
  result_id INT AUTO_INCREMENT PRIMARY KEY,
  scenario_id INT NOT NULL,
  estimated_cost_per_m3 DOUBLE NULL,
  estimated_energy_kwh_per_m3 DOUBLE NULL,
  estimated_recovery_pct DOUBLE NULL,
  predicted_values JSON NULL,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (scenario_id) REFERENCES treatment_scenarios(scenario_id) ON DELETE CASCADE
);

SHOW TABLES;




USE aquatwin;

-- Table 7: Post-treatment non-potable reuse checks
CREATE TABLE reuse_assessments (
  assessment_id INT AUTO_INCREMENT PRIMARY KEY,
  sample_id INT NOT NULL,
  reuse_type VARCHAR(120) NOT NULL,
  criteria_version VARCHAR(80) NOT NULL,
  assessment_status ENUM('meets_configured_criteria', 'fails_criteria', 'incomplete', 'not_assessed') NOT NULL DEFAULT 'not_assessed',
  details JSON NULL,
  assessed_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (sample_id) REFERENCES samples(sample_id) ON DELETE CASCADE
);

-- Table 8: Generated PDF / summary reports
CREATE TABLE reports (
  report_id INT AUTO_INCREMENT PRIMARY KEY,
  facility_id INT NOT NULL,
  report_type VARCHAR(80) NOT NULL,
  file_reference VARCHAR(255) NOT NULL,
  generated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (facility_id) REFERENCES facilities(facility_id) ON DELETE CASCADE
);

SHOW TABLES;


