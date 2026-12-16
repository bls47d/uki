import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'semantic engine requires NumPy')
class SemanticShortlistTests(unittest.TestCase):
    def test_unusable_ads_do_not_take_shortlist_slots(self):
        import numpy as np

        from uki.market.semantic import SHORTLIST_SIZE, estimate

        n = SHORTLIST_SIZE + 2
        pay = np.full(n, np.nan)
        pay[-1] = 500_000
        undisclosed = np.zeros(n, dtype=bool)
        undisclosed[-2] = True
        predictions = np.full(n, 450_000.0)
        result = estimate(np.linspace(1., 0., n), pay, undisclosed, predictions)
        self.assertEqual((result.advertised_count, result.predicted_count), (1, 1))

    def test_pay_only_path_does_not_let_unpriced_ads_take_shortlist_slots(self):
        import numpy as np

        from uki.market.semantic import SHORTLIST_SIZE, estimate

        n = SHORTLIST_SIZE + 1
        pay = np.full(n, np.nan)
        pay[-1] = 250_000
        result = estimate(np.linspace(1., 0., n), pay, np.ones(n, dtype=bool),
                          np.full(n, 500_000.), use_predictions=False)
        self.assertEqual((result.advertised_count, result.predicted_count), (1, 0))
        self.assertEqual(result.estimate_kzt, 250_000)

    def test_early_career_checks_other_families_for_internships_before_junior_jobs(self):
        import numpy as np

        from uki.market.semantic import estimate_early_career

        scores = np.array([.91] * 5 + [.90] * 5)
        index = {
            'family': np.array(['ml_ai'] * 5 + ['software'] * 5),
            'matching_scope': np.array(['junior'] * 5 + ['intern'] * 5),
            'pay': np.array([600_000.] * 5 + [200_000.] * 5),
            'undisclosed': np.zeros(10, dtype=bool),
            'predictions': np.full(10, np.nan),
        }
        result = estimate_early_career(scores, index)
        self.assertEqual((result.comparison_family, result.comparison_scope, result.estimate_kzt),
                         ('software', 'same_role_internships', 200_000))

        result = estimate_early_career(scores, index, junior_first=True)
        self.assertEqual((result.comparison_family, result.comparison_scope, result.estimate_kzt),
                         ('ml_ai', 'same_role_junior_benchmark', 600_000))

        index['pay'][-1] = np.nan
        scores[-1] = -np.inf
        result = estimate_early_career(scores, index)
        self.assertEqual((result.comparison_family, result.comparison_scope, result.estimate_kzt),
                         ('ml_ai', 'same_role_junior_benchmark', 600_000))

    def test_undated_work_requires_a_named_organization_and_concrete_deliverable(self):
        from uki.market.semantic import resume_experience_scope, early_employer_work_evidence

        text = """Second-year computer science student
Practical skills
Experience and Projects
Data analyst at Example Logistics
Deployed a dashboard to track missing shipments for regional dispatch.
Academic projects
Built a game for coursework using Unity.
Education
Example University
"""
        self.assertEqual(resume_experience_scope(text), (0, True))
        self.assertIn("missing shipments", early_employer_work_evidence(text))
        self.assertNotIn("Unity", early_employer_work_evidence(text))
        self.assertEqual(early_employer_work_evidence(text.replace(" at Example Logistics", "")), "")
        self.assertEqual(early_employer_work_evidence(text.replace(
            "Deployed a dashboard to track missing shipments for regional dispatch.",
            "Explored Python and attended team meetings.",
        )), "")
        self.assertEqual(early_employer_work_evidence(text.replace(
            "Deployed a dashboard to track missing shipments for regional dispatch.",
            "Developing a dashboard to track missing shipments for regional dispatch.",
        )), "")

    def test_dated_employer_integration_counts_as_concrete_work(self):
        from uki.market.semantic import early_employer_work_evidence, resume_experience_scope

        text = """Second-year computer science student
Experience
Example Learning | AI Engineer, May 2024 - August 2024
Integrated the chatbot with external APIs to retrieve real-time information for customers.
Projects
Integrated three tools for a personal chatbot prototype.
Education
Example University
"""
        self.assertEqual(resume_experience_scope(text), (4, True))
        evidence = early_employer_work_evidence(text)
        self.assertIn("real-time information", evidence)
        self.assertNotIn("prototype", evidence)

    def test_undated_work_compares_levels_by_relevance_and_excludes_senior_roles(self):
        import numpy as np

        from uki.market.semantic import estimate_early_career

        scores = np.array([.92] * 5 + [.91] * 5 + [.99] * 5)
        index = {
            'family': np.array(['software'] * 15),
            'matching_scope': np.array(['intern'] * 5 + ['junior'] * 5 + ['senior'] * 5),
            'pay': np.array([180_000.] * 5 + [310_000.] * 5 + [900_000.] * 5),
            'undisclosed': np.zeros(15, dtype=bool),
            'predictions': np.full(15, np.nan),
        }
        result = estimate_early_career(scores, index, compare_levels=True)
        self.assertEqual(result.estimate_kzt, 180_000)
        scores[5:10] = .93
        result = estimate_early_career(scores, index, compare_levels=True)
        self.assertEqual(result.estimate_kzt, 310_000)

    def test_coaching_and_non_delivery_residency_do_not_count_as_professional_tenure(self):
        from uki.market.semantic import resume_experience_scope

        text = """Second-year computer science student
Experience
Startup Hub — Resident May 2026 – August 2026
• Conducted interviews with small business owners.
University Lab — Software Developer September 2025 – January 2026
• Built a search tool for the university library.
School — Coach September 2023 – June 2025
• Ran group training for the programming competition.
Projects
Junior CV Engineer practice project March 2025
"""
        self.assertEqual(resume_experience_scope(text), (5, True))

    def test_junior_preference_requires_delivery_within_dated_role(self):
        from uki.market.semantic import junior_work_evidence, work_role_blocks

        lines = [
            'Experience', 'Company January 2023 – June 2023', 'Junior Computer Vision Engineer',
            '• Built a liveness detector for the login system.',
            '• Implemented an API for the camera stream.',
            'Projects', '• Developed a personal forecasting model for a course.',
        ]
        evidence = junior_work_evidence(work_role_blocks(lines))
        self.assertIn('Junior Computer Vision Engineer', evidence)
        self.assertNotIn('forecasting', evidence)
        lines[2] = 'Junior Computer Vision Engineer Intern'
        self.assertEqual(junior_work_evidence(work_role_blocks(lines)), '')

    def test_mixed_section_keeps_dated_research_but_excludes_personal_project_dates(self):
        from uki.market.semantic import resume_scope_evidence

        text = """Education
Bachelor of Computer Science
Experience & Projects
Bioinformatics Research Fellow June 2022 – August 2022
University Computer Science Department
• Developed a model to reconstruct mutation histories from samples.
• Analyzed cancer mutation data with Python and Bayesian software.
Personal forecasting project January 2020 – December 2021
• Developed a forecasting model for a data science course.
• Created a dashboard to visualize historical price changes.
"""
        months, early, evidence, graduate = resume_scope_evidence(text)
        self.assertEqual((months, early, graduate), (3, True, False))
        self.assertIn('Bioinformatics Research Fellow', evidence)
        self.assertNotIn('forecasting', evidence)

        masters = text.replace('Bachelor of Computer Science', 'Master of Science in Bioinformatics')
        months, early, _, graduate = resume_scope_evidence(masters)
        self.assertEqual((months, early, graduate), (3, False, True))

    def test_numbered_headings_and_wrapped_duties_recover_junior_work_in_undated_cv(self):
        from uki.market.semantic import resume_scope_evidence

        text = """Experience 04
August 2021 - Present - Retail Company
Junior Backend Developer
Development and support of a Python
service for the order system.
Developing an API for
the checkout application.
October 2021 - Present - Analytics Lab
Data Assistant
Education 05
Bachelor of Computer Science
"""
        months, early, evidence, _ = resume_scope_evidence(text)
        self.assertEqual((months, early), (3, True))
        self.assertIn('Developing an API for the checkout application.', evidence)

    def test_awards_and_bootcamp_do_not_extend_tenure(self):
        from uki.market.semantic import resume_scope_evidence

        text = """Experience
Data Analyst Intern July 2023 - November 2023
Summer Developer Bootcamp
Full Stack Developer June 2022 - August 2022
• Built a website while completing daily lessons.
Leadership and Awards
Academic Council Member January 2022 - November 2023
"""
        self.assertEqual(resume_scope_evidence(text)[:2], (5, True))

    def test_decorated_sections_and_numeric_dates_never_count_education_as_work(self):
        from datetime import date
        from uki.resume.evidence import normalized_lines, section, work_duration

        text = """Technical Experience _____________________
Analyst 2021.09 - 2021.12
Analyst август 2025 – По
настоящее время
E D U C AT I O N & C E R T I F I C AT E S
Bachelor of Computer Science 2016-2020
"""
        lines = normalized_lines(text)
        self.assertEqual(section(lines[0]), 'experience')
        self.assertEqual(section(lines[3]), 'education')
        self.assertEqual(work_duration(lines, date(2025, 10, 1))[0], 7)

    def test_stacked_layout_requires_repeated_aligned_work_date_pairs(self):
        from uki.resume.pdf import stacked_work_dates

        rows = [
            'Work Experience',
            '    Current    Quantitative developer',
            '    Mar 2022   Investment research',
            '',
            '    Sep 2021   Data analyst',
            '    Mar 2020   Portfolio analysis',
            '',
            'Education',
            '    May 2020   University',
            '    Sep 2016   Department',
        ]
        restored = stacked_work_dates('\n'.join(rows))
        self.assertIn('Quantitative developer | Mar 2022 - Current', restored)
        self.assertIn('Data analyst | Mar 2020 - Sep 2021', restored)
        self.assertIn(rows[-1], restored)
        self.assertEqual(stacked_work_dates('\n'.join(rows[:3])), '')

    def test_work_date_quality_distinguishes_attached_dates_from_detached_dates(self):
        from uki.resume.pdf import dated_work_count

        intact = ['Education', 'University August 2024 - Present', 'Experience',
                  'Remote Internship November 2021 - January 2022',
                  'Internship June 2023 - August 2023']
        crossed = ['Education', 'University', 'Experience', 'Remote Internship',
                   'August 2024 - Present', 'November 2021 - January 2022',
                   'June 2023 - August 2023']
        self.assertEqual(dated_work_count(intact, attached=True), 2)
        self.assertEqual(dated_work_count(crossed), 3)
        self.assertEqual(dated_work_count(crossed, attached=True), 0)

    def test_ocr_icons_do_not_hide_section_headings(self):
        from uki.resume.evidence import normalized_lines, section
        from uki.resume.pdf import clean_ocr_text

        lines = normalized_lines(clean_ocr_text('Ш EDUCATION\nUniversity\nWy EXPERIENCE\nSoftware Developer'))
        self.assertEqual([section(line) for line in lines], ['education', None, 'experience', None])

    def test_documented_industry_delivery_can_supply_junior_evidence_without_a_grade(self):
        from uki.market.semantic import resume_scope_evidence

        text = """CV updated 1 August 2024
Experience
Computer Vision Engineer May 2024 – July 2024
• Developed a detector to identify components for quality checks.
• Deployed an inference service for the assembly line.
"""
        months, early, evidence, _ = resume_scope_evidence(text)
        self.assertEqual((months, early), (3, True))
        self.assertIn('Computer Vision Engineer', evidence)
        self.assertEqual(resume_scope_evidence(text.replace('Deployed', 'Prototyped'))[2], '')

    def test_reports_used_for_monitoring_are_concrete_analyst_deliverables(self):
        from uki.market.semantic import resume_scope_evidence

        text = """Experience
Data Analyst May 2024 – July 2024
• Analyzed customer trends and forecasted demand by segment.
• Implemented installer work reports for weekly operations monitoring and analysis.
"""
        self.assertIn('installer work reports', resume_scope_evidence(text)[2])

    def test_substantial_placement_can_qualify_without_a_count_or_duration_threshold(self):
        from uki.market.semantic import resume_scope_evidence

        text = """Education
Bachelor of Engineering
Experience
Software Engineering Intern May 2024 – May 2024
• Built a search index that lets support staff retrieve earlier customer tickets.
Projects
• Built a forecasting model for a class competition.
"""
        months, early, evidence, _ = resume_scope_evidence(text)
        self.assertEqual((months, early), (1, True))
        self.assertIn("search index", evidence)
        self.assertNotIn("class competition", evidence)
        vague_placement = text.replace(
            'Built a search index that lets support staff retrieve earlier customer tickets.',
            'Attended daily team meetings and learned how to use Git.',
        )
        self.assertEqual(resume_scope_evidence(vague_placement)[2], '')
