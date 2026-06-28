# Generation Scenarios

The benchmark uses three synthetic product-review generation scenarios.

## `scenario_1`: Title-Only Generation

The generator receives only a product title and writes a complete review.

```text
Write a customer product review for: {product_title}

{length_instruction}

Format your response as:
RATING: [integer from 1 to 5]
TITLE: [review title here]
TEXT: [review text here - {TARGET_LENGTH} LENGTH]
```

## `scenario_2`: Human-Seeded Generation

The generator receives an authentic review title and body, then writes its own product review.

```text
Here is a customer review:

Review Title:
{original_title}

Review Body:
{original_text}

Now write your own product review.

{length_instruction}

Format your response as:
RATING: [integer from 1 to 5]
TITLE: [review title here]
TEXT: [review body here - {TARGET_LENGTH} LENGTH]
```

## `scenario_3`: Metadata-Grounded Generation

The generator receives product metadata and a target rating derived from the source review.

```text
Generate a product review for:

    **Product Information:**
    - Product: {product_title}
    - Category: {category}
    - Price: ${price}

    **Product Features:**
    {features}

    **Product Description:**
    {description}

    **Review Requirements:**
    - Target Rating: {target_rating} stars

    {length_instruction}

    Format your response as:
    RATING: {target_rating}
    TITLE: [review title here]
    TEXT: [review body - {TARGET_LENGTH} LENGTH]
```

## Length Instructions

- `very_short`: 5-25 words
- `short`: 25-60 words
- `medium`: 60-120 words
- `long`: 120-200 words

