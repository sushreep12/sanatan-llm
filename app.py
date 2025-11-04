import streamlit as st

# Title for your mini app
st.title("🕉️ Sanatan Spirituality Q&A")

# Your tiny “knowledge base”
qa_pairs = {
    "Explain Bhagavad Gita 2.47 in simple words":
        "You have the right to perform your duties, but never to the fruits of your actions. Focus on your work, not on the outcome.",
    "What is karma yoga?":
        "Karma Yoga means doing your duty selflessly without attachment to results.",
    "Who is Lord Krishna?":
        "Lord Krishna is considered the eighth incarnation of Lord Vishnu, who guides humanity towards righteousness and devotion.",
    "What is dharma?":
        "Dharma means the righteous path — doing what is morally and ethically right according to one’s role and situation.",
    "What is moksha?":
        "Moksha is liberation from the cycle of birth and death, achieved through self-realization and detachment."
}

# Input box for user question
question = st.text_input("🙏 Ask your question about Sanatan Dharma:")

# Button click event
if st.button("Get Answer"):
    answer = qa_pairs.get(question.strip(), "Sorry, I don't know the answer to that yet.")
    st.markdown(f"### 🪔 Answer:\n{answer}")
