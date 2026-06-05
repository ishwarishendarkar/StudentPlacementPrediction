import pdfplumber

def extract_text_from_pdf(
    pdf_file
):

    text = ""

    with pdfplumber.open(
        pdf_file
    ) as pdf:

        for page in pdf.pages:

            extracted = page.extract_text()

            if extracted:

                text += extracted

    return text


def extract_skills(
    text
):

    skills_list = [

        "python",
        "java",
        "sql",
        "machine learning",
        "deep learning",
        "communication",
        "data analysis",
        "power bi",
        "excel",
        "c++"

    ]

    found_skills = []

    text = text.lower()

    for skill in skills_list:

        if skill in text:

            found_skills.append(
                skill
            )

    return found_skills